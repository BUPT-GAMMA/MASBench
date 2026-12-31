#!/usr/bin/env python
# -*- coding: utf-8 -*-


import os
import json
import glob
from typing import Dict, List, Tuple, Optional, Any
from enum import Enum
from datetime import datetime
from team_generator import TeamMember
import uuid
import abc

from activity import ActivityType
from team_generator import TeamGenerator

class TaskType(Enum):
    MEETING = "meeting"
    COLLABORATIVE_DUTY = "collaborative_duty"

class TaskPlan:
    def __init__(
        self, 
        task_id: str, 
        task_type: TaskType, 
        task_name: str, 
        start_time: int, 
        end_time: int,
        time_unit: str,
        description: str = "",
        assignments: Dict[int, List[str]] = None
    ):
        self.task_id = task_id
        self.task_type = task_type
        self.task_name = task_name
        self.start_time = start_time
        self.end_time = end_time
        self.time_unit = time_unit
        self.assignments = assignments or {}
        self.description = description

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type.value,
            "task_name": self.task_name,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "time_unit": self.time_unit,
            "assignments": self.assignments,
            "description": self.description
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TaskPlan':
        task_type_str = data.get("task_type")
        task_type = None
        for type_enum in TaskType:
            if type_enum.value == task_type_str:
                task_type = type_enum
                break
        
        if task_type is None:
            raise ValueError(f"Unknown task type: {task_type_str}")
        
        return cls(
            task_id=data.get("task_id"),
            task_type=task_type,
            task_name=data.get("task_name"),
            start_time=data.get("start_time"),
            end_time=data.get("end_time"),
            time_unit=data.get("time_unit"),
            assignments=data.get("assignments", {}),
            description=data.get("description", "")
        )


class BaseGroundTruth(abc.ABC):
    def __init__(self):
        self.team = None
        self.task_plans = []
        self.task_specs = []
    
    def load_team_schedule(self, file_path: str) -> bool:
        try:
            self.team = TeamGenerator.from_member_jsons(file_path)
            print(f"Loaded team schedule: {file_path}")
            print(f"Team name: {self.team.team_name}")
            print(f"Team members: {len(self.team.members)}")
            return True
        except Exception as e:
            print(f"Failed to load team schedule: {str(e)}")
            return False
    
    def find_latest_team_schedule(self, output_dir: str = None) -> Optional[str]:
        if output_dir is None:
            output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
        
        pattern = os.path.join(output_dir, "three_step_schedule_*_final.json")
        files = glob.glob(pattern)
        
        if not files:
            print(f"No team schedule file found in {output_dir}")
            return None
        
        print(f"Found the latest team schedule file")
        return files
    
    @abc.abstractmethod
    def find_plans(self, **kwargs) -> List[TaskPlan]:
        pass
    
    def find_all_task_plans(self, task_specs: List[Dict], limit_per_type: int = 100) -> Dict[str, List[TaskPlan]]:
        self.task_specs = task_specs
        
        if self.team is None:
            print("No team schedule loaded; load one first")
            return {}
        
        task_handlers = {
            TaskType.MEETING.value: MeetingGroundTruth(),
            TaskType.COLLABORATIVE_DUTY.value: CollaborativeDutyGroundTruth()
        }
        
        for handler in task_handlers.values():
            handler.team = self.team
        
        all_plans = {}
        
        for spec in task_specs:
            task_type = spec.get("type")
            if task_type not in task_handlers:
                print(f"Warning: Unknown task type '{task_type}'")
                continue
            
            handler = task_handlers[task_type]
            plans = handler.find_plans(**spec)
            
            if plans:
                all_plans[task_type] = plans[:limit_per_type]
                print(f"Found {len(plans)} feasible {task_type} plans; retaining {min(len(plans), limit_per_type)}")
            else:
                all_plans[task_type] = []
                print(f"No feasible {task_type} plans found")
        
        return all_plans
    
    def save_plans_to_json(self, plans: Dict[str, List[TaskPlan]], file_path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        
        result = {}
        
        for task_type, task_plans in plans.items():
            if task_plans:
                first_plan = task_plans[0]
                task_name = first_plan.task_name
                duration = first_plan.end_time - first_plan.start_time
            else:
                task_name = "Unknown task"
                duration = 0
                for spec in self.task_specs:
                    if spec.get("type") == task_type:
                        task_name = spec.get("name", task_name)
                        if task_type == TaskType.MEETING.value:
                            duration = spec.get("duration", duration)
                        else:
                            start_time = spec.get("start_time", 0)
                            end_time = spec.get("end_time", 0)
                            duration = end_time - start_time
                        break
            
            task_info = {
                "task": task_name,
                "task_type": task_type,
                "duration": duration,
                "solutions": []
            }
            
            if task_plans:
                if task_type == TaskType.MEETING.value:
                    self._add_meeting_solutions(task_info, task_plans)
                elif task_type == TaskType.COLLABORATIVE_DUTY.value:
                    self._add_collaborative_duty_solutions(task_info, task_plans)
            
            result[task_type] = task_info
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=4)
        
        print(f"Task plans saved to: {file_path}")
    
    def _add_meeting_solutions(self, task_info: Dict, task_plans: List[TaskPlan]) -> None:
        for solution_idx, plan in enumerate(task_plans):
            solution = {
                "solution_id": solution_idx,
                "start_time": plan.start_time,
                "end_time": plan.end_time
            }
            task_info["solutions"].append(solution)
    
    def _add_rotation_duty_solutions(self, task_info: Dict, task_plans: List[TaskPlan]) -> None:
        for solution_idx, plan in enumerate(task_plans):
            shifts = {}
            
            time_points = sorted(plan.assignments.keys())
            
            current_shift_start = None
            current_member = None
            
            for t in time_points:
                member_id = plan.assignments[t][0] if plan.assignments[t] else None
                
                if current_member != member_id or current_shift_start is None:
                    if current_shift_start is not None:
                        end_time = t
                        shifts[current_shift_start] = {
                            "member_id": current_member,
                            "end_time": end_time
                        }
                    
                    current_shift_start = t
                    current_member = member_id
            
            if current_shift_start is not None:
                shifts[current_shift_start] = {
                    "member_id": current_member,
                    "end_time": plan.end_time
                }
            
            shift_list = []
            rank = 1
            for start_time in sorted(shifts.keys()):
                shift_info = shifts[start_time]
                member_id = shift_info["member_id"]
                end_time = shift_info["end_time"]
                
                member_name = "Unknown"
                if member_id in self.team.members:
                    member_name = self.team.members[member_id].name
                
                shift_list.append({
                    "rank": rank,
                    "member": {
                        "id": member_id,
                        "name": member_name
                    },
                    "start_time": start_time,
                    "end_time": end_time
                })
                rank += 1
            
            solution = {
                "solution_id": solution_idx,
                "shifts": shift_list
            }
            task_info["solutions"].append(solution)
    
    def _add_collaborative_duty_solutions(self, task_info: Dict, task_plans: List[TaskPlan]) -> None:
        for solution_idx, plan in enumerate(task_plans):
            time_slots = []
            for t in sorted(plan.assignments.keys()):
                available_member_ids = plan.assignments[t]
                available_members = []
                
                for member_id in available_member_ids:
                    if member_id in self.team.members:
                        member_name = self.team.members[member_id].name
                        available_members.append({
                            "id": member_id,
                            "name": member_name
                        })
                
                time_slots.append({
                    "day": t,
                    "available_members": available_members
                })
            
            solution = {
                "solution_id": solution_idx,
                "start_time": plan.start_time,
                "end_time": plan.end_time,
                "time_slots": time_slots
            }
            task_info["solutions"].append(solution)
    
    @classmethod
    def load_plans_from_json(cls, file_path: str) -> Dict[str, List[TaskPlan]]:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        loaded_plans = {}
        for task_type, task_info in data.items():
            if "solutions" in task_info:
                solutions = task_info.get("solutions", [])
                task_plans = []
                
                for solution in solutions:
                    if task_type == TaskType.MEETING.value:
                        plan_data = {
                            "task_id": str(solution.get("solution_id")),
                            "task_type": task_type,
                            "task_name": task_info.get("task"),
                            "start_time": solution.get("start_time"),
                            "end_time": solution.get("end_time"),
                            "time_unit": "hours",
                            "description": ""
                        }
                        task_plans.append(TaskPlan.from_dict(plan_data))
                
                loaded_plans[task_type] = task_plans
            else:
                loaded_plans[task_type] = [TaskPlan.from_dict(plan_data) for plan_data in data.get(task_type, [])]
        
        return loaded_plans


class MeetingGroundTruth(BaseGroundTruth):
    def find_plans(self, **kwargs) -> List[TaskPlan]:
        if self.team is None:
            print("No team schedule loaded; load one first")
            return []
        
        duration = kwargs.get("duration", 1)
        if next(iter(self.team.members.values())).schedule.time_unit.startswith("minutes_"):
            duration = duration // int(next(iter(self.team.members.values())).schedule.time_unit.split('_')[1]) 
        else:
            duration = duration // 60
        task_name = kwargs.get("name", "Meeting")
        description = kwargs.get("description", "")
        required_members = kwargs.get("required_members")
        start_range = kwargs.get("start_range")
        
        available_times = self.team.generate_meeting_times(
            duration=duration,
            required_members=required_members,
            start_range=start_range
        )
        
        plans = []
        for start_time in available_times:
            members_to_assign = required_members
            if members_to_assign is None:
                members_to_assign = list(self.team.members.keys())
            
            assignments = {}
            for t in range(start_time, start_time + duration):
                assignments[t] = members_to_assign
            
            plan = TaskPlan(
                task_id=str(uuid.uuid4()),
                task_type=TaskType.MEETING,
                task_name=task_name,
                start_time=start_time,
                end_time=start_time + duration,
                time_unit=next(iter(self.team.members.values())).schedule.time_unit,
                assignments=assignments,
                description=description
            )
            plans.append(plan)
        
        return plans


class CollaborativeDutyGroundTruth(BaseGroundTruth):
    def find_plans(self, **kwargs) -> List[TaskPlan]:
        if self.team is None:
            print("No team schedule loaded; load one first")
            return []
        
        task_name = kwargs.get("name", "Joint shift")
        description = kwargs.get("description", "")
        duration = kwargs.get("duration", 1)

        time_unit = next(iter(self.team.members.values())).schedule.time_unit
        if time_unit.startswith("minutes_"):
            duration = duration // int(time_unit.split('_')[1])
        else:
            duration = duration // 60
        
        available_times, available_ids = self.team.generate_collaborative_duty_times(
            duration=duration
        )
        plans = []
        if available_times:
            week_day = len(available_ids[0])
            for i, start_time in enumerate(available_times):
                assignments = {}
                for t in range(week_day):
                    assignments[t] = available_ids[i][t]
                plan = TaskPlan(
                    task_id=str(uuid.uuid4()),
                    task_type=TaskType.COLLABORATIVE_DUTY,
                    task_name=task_name,
                    start_time=start_time,
                    end_time=start_time + duration,
                    time_unit=time_unit,
                    assignments=assignments,
                    description=description
                )
                plans.append(plan)
        
        return plans



class GroundTruth(BaseGroundTruth):
    def find_meeting_plans(self, **kwargs) -> List[TaskPlan]:
        meeting_gt = MeetingGroundTruth()
        meeting_gt.team = self.team
        return meeting_gt.find_plans(**kwargs)
    
    def find_collaborative_duty_plans(self, **kwargs) -> List[TaskPlan]:
        collaborative_gt = CollaborativeDutyGroundTruth()
        collaborative_gt.team = self.team
        return collaborative_gt.find_plans(**kwargs)
    
    def find_plans(self, **kwargs) -> List[TaskPlan]:
        task_type = kwargs.get("type")
        if task_type == TaskType.MEETING.value:
            return self.find_meeting_plans(**kwargs)
        elif task_type == TaskType.COLLABORATIVE_DUTY.value:
            return self.find_collaborative_duty_plans(**kwargs)
        else:
            print(f"Warning: Unknown task type '{task_type}'")
            return []


def main():
    ground_truth = GroundTruth()
    
    file_path = 'time\\output\\three_step_minutes\\minutes_10\\20250910_202936'
    team_schedule_file = ground_truth.find_latest_team_schedule(file_path)
    if not team_schedule_file:
        print("No team schedule file found; exiting")
        return
    
    if not ground_truth.load_team_schedule(team_schedule_file):
        print("Failed to load team schedule; exiting")
        return
    
    task_specs = [
        {
            "type": TaskType.MEETING.value,
            "name": "Weekly project meeting",
            "duration": 120,
            "description": "Discuss project progress and issues"
        },
        {
            "type": TaskType.COLLABORATIVE_DUTY.value,
            "name": "System monitoring shift",
            "duration": 180,
            "description": "Monitor system operation and handle alerts"
        }
    ]
    
    all_plans = ground_truth.find_all_task_plans(task_specs)
    
    if all_plans:
        output_dir = os.path.dirname(team_schedule_file[0])
        plans_file = os.path.join(output_dir, f"task_plans")
        
        ground_truth.save_plans_to_json(all_plans, plans_file)
        print(f"All task plans saved to: {plans_file}")
        
        print("\nTask plan statistics:")
        for task_type, plans in all_plans.items():
            print(f"{task_type}: {len(plans)} feasible plans")
    else:
        print("No feasible task plans found")


if __name__ == "__main__":
    main()