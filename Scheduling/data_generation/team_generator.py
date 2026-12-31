#!/usr/bin/env python
# -*- coding: utf-8 -*-


import os
import json
from typing import Dict, List, Optional, Tuple
import random
from datetime import datetime

from schedule import Schedule
from activity import ActivityType

class TeamMember:
    def __init__(self, member_id: int, name: str, schedule: Optional[Schedule] = None):
        self.member_id = member_id
        self.name = name
        self.schedule = schedule
    
    def __repr__(self) -> str:
        return f"TeamMember(id={self.member_id}, name='{self.name}')"
    
    def to_dict(self) -> Dict:
        result = {
            "member_id": self.member_id,
            "name": self.name
        }
        
        if self.schedule:
            activities_json = []
            for act in self.schedule.activities:
                act_copy = act.copy()
                if 'activity_type' in act_copy and hasattr(act_copy['activity_type'], 'value'):
                    act_copy['activity_type'] = act_copy['activity_type'].value
                activities_json.append(act_copy)
                
            result["schedule"] = {
                "start_time": self.schedule.start_time,
                "end_time": self.schedule.end_time,
                "time_unit": self.schedule.time_unit,
                "activities": activities_json
            }
        return result


class TeamGenerator:
    def __init__(self, team_name: str = "Default team"):
        self.team_name = team_name
        self.members = {}  # Dict[member_id, TeamMember]
        self.team_id = 0
        self.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._next_member_id = 0
    
    def add_member(self, name: str, member_id: Optional[int] = None) -> int:
        if member_id is None:
            member_id = self._next_member_id
            self._next_member_id += 1
        else:
            self._next_member_id = max(self._next_member_id, member_id + 1)
        
        if member_id in self.members:
            raise ValueError(f"Member ID '{member_id}' already exists")
        
        self.members[member_id] = TeamMember(member_id, name)
        return member_id
    
    def remove_member(self, member_id: int) -> bool:
        if member_id in self.members:
            del self.members[member_id]
            return True
        return False
    
    def get_member(self, member_id: int) -> Optional[TeamMember]:
        return self.members.get(member_id)
    
    def generate_random_schedules(
        self, 
        start_time: int, 
        end_time: int, 
        time_unit: str,
        rest_times: Optional[Dict] = None,
        descriptions_busy: List[str] = ["work", "study", "meeting", "exercise", "shopping", "reading", "watch movie", "do housework"],
        descriptions_free: List[str] = ["leisure", "entertainment", "relaxation", "social activity"],
        variation_level: float = 0.3
    ) -> None:
        if not self.members:
            raise ValueError("The team has no members; add members first")
        
        valid_time_units = ['minutes_10', 'minutes_15', 'hours']
        if time_unit not in valid_time_units:
            raise ValueError(f"Invalid time unit: {time_unit}; valid options: {', '.join(valid_time_units)}")
        
        base_schedule = Schedule.from_random(
            start_time=start_time,
            end_time=end_time,
            time_unit=time_unit,
            rest_times=rest_times,
            descriptions_busy=descriptions_busy,
            descriptions_free=descriptions_free
        )
        
        for member_id, member in self.members.items():
            if variation_level <= 0:
                member_schedule = Schedule(start_time, end_time, time_unit)
                member_schedule.activities = [activity.copy() for activity in base_schedule.activities]
                
            elif variation_level >= 1:
                member_schedule = Schedule.from_random(
                    start_time=start_time,
                    end_time=end_time,
                    time_unit=time_unit,
                    rest_times=rest_times,
                    descriptions_busy=descriptions_busy,
                    descriptions_free=descriptions_free
                )
                
            else:
                member_schedule = Schedule(start_time, end_time, time_unit)
                
                member_schedule.activities = []
                
                for activity in base_schedule.activities:
                    activity_copy = activity.copy()
                    
                    if activity_copy['activity_type'] != ActivityType.REST.value and random.random() < variation_level:
                        if random.random() < 0.3:
                            if activity_copy['activity_type'] == ActivityType.BUSY.value:
                                activity_copy['activity_type'] = ActivityType.FREE.value
                                activity_copy['description'] = f"Free: {random.choice(descriptions_free)}"
                            else:
                                activity_copy['activity_type'] = ActivityType.BUSY.value
                                activity_copy['description'] = f"Busy: {random.choice(descriptions_busy)}"
                        else:
                            if activity_copy['activity_type'] == ActivityType.BUSY.value:
                                activity_copy['description'] = f"Busy: {random.choice(descriptions_busy)}"
                            else:
                                activity_copy['description'] = f"Free: {random.choice(descriptions_free)}"
                    
                    member_schedule.activities.append(activity_copy)
            
            member.schedule = member_schedule
    
    def to_json(self, file_path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        
        team_data = {
            "team_id": self.team_id,
            "team_name": self.team_name,
            "created_at": self.created_at,
            "members": [member.to_dict() for member_id, member in self.members.items()]
        }
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(team_data, f, ensure_ascii=False, indent=4)
    
    @classmethod
    def from_json(cls, file_path: str) -> 'TeamGenerator':
        with open(file_path, 'r', encoding='utf-8') as f:
            team_data = json.load(f)
        
        team_generator = cls(team_name=team_data.get("team_name", "Default team"))
        team_generator.team_id = team_data.get("team_id", 0)
        team_generator.created_at = team_data.get("created_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        
        max_member_id = -1
        for member_data in team_data.get("members", []):
            member_id = member_data.get("member_id")
            if isinstance(member_id, str):
                try:
                    member_id = int(member_id)
                except ValueError:
                    member_id = len(team_generator.members)
            
            name = member_data.get("name")
            max_member_id = max(max_member_id, member_id)
            
            member = TeamMember(member_id, name)
            
            if "schedule" in member_data:
                schedule_data = member_data["schedule"]
                schedule = Schedule(
                    start_time=schedule_data.get("start_time", 0),
                    end_time=schedule_data.get("end_time", 0),
                    time_unit=schedule_data.get("time_unit", "hours")
                )
                schedule.activities = schedule_data.get("activities", [])
                member.schedule = schedule
            
            team_generator.members[member_id] = member
        
        team_generator._next_member_id = max_member_id + 1
        
        return team_generator
    
    @classmethod
    def from_member_jsons(cls, file_paths: List[str], team_name: str = "Default team") -> 'TeamGenerator':
        team_generator = cls(team_name=team_name)
        team_generator.team_id = 0
        team_generator.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        max_member_id = -1
        for file_path in file_paths:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f) 
            member_id = data.get("member_id")
            if isinstance(member_id, str):
                try:
                    member_id = int(member_id)
                except ValueError:
                    member_id = None
            if member_id is None or not isinstance(member_id, int) or member_id in team_generator.members:
                member_id = max([*team_generator.members.keys(), -1]) + 1

            name = data.get("name", f"Member{member_id}")
            max_member_id = max(max_member_id, member_id)

            member = TeamMember(member_id, name)

            if "activities" in data:
                schedule = Schedule(
                    start_time=data.get("start_time", 0),
                    end_time=data.get("end_time", 0),
                    time_unit=data.get("time_unit", "hours"),
                    member_id=data.get("member_id", 0),
                    member_name=data.get("member_name", "Member0"),
                    week_day=data.get("week_day", 7)
                )
                schedule.activities = data.get("activities", [])
                schedule.tags = data.get("tags", [])
                member.schedule = schedule

            team_generator.members[member_id] = member

        team_generator._next_member_id = max_member_id + 1
        return team_generator
    
    def generate_meeting_times(
        self, 
        duration: int, 
        required_members: Optional[List[int]] = None,
        start_range: Optional[Tuple[int, int]] = None
    ) -> List[int]:
        if not self.members:
            raise ValueError("The team has no members; add members first")
        
        if required_members is None:
            required_members = list(self.members.keys())
        
        for member_id in required_members:
            if member_id not in self.members:
                raise ValueError(f"Member ID '{member_id}' does not exist in the team")
            if not self.members[member_id].schedule:
                raise ValueError(f"Member '{self.members[member_id].name}' (ID: {member_id}) has no schedule")
        
        start_time = self.members[required_members[0]].schedule.start_time
        end_time = self.members[required_members[0]].schedule.end_time
        
        start = start_range[0] if start_range else start_time
        end = start_range[1] if start_range else end_time

        time_unit = self.members[required_members[0]].schedule.time_unit
        if time_unit == 'hours':
            factor = 1
        elif time_unit.startswith('minutes_'):
            factor = 60 // int(time_unit.split('_')[1])
        else:
            raise ValueError(f"Unsupported time unit: {time_unit}")
        unit_per_day = 24 * factor
        
        if end <= start or duration <= 0:
            return []
        
        total_slots = end_time - start_time
        
        def build_occupancy_slots(member: TeamMember, start: int, end: int) -> List[str]:
            slots = ['NONE'] * (end - start)
            sched = member.schedule
            if not sched:
                return slots
            for act in sched.activities:
                duration = act.get('duration', '0:00').split('-')
            
                act_start = max(sched._reverse_format_time(duration[0], act.get('date', 0)), start)
                act_end = min(sched._reverse_format_time(duration[1], act.get('date', 0)), end)
                if act_end <= act_start:
                    act_end += unit_per_day
                atype = 'BUSY'
                for t in range(act_start, act_end):
                    idx = t - start
                    if atype == 'BUSY':
                        slots[idx] = 'BUSY'
                    else:
                        slots[idx] = 'NONE'
            return slots
        
        member_slots: List[List[str]] = [
            build_occupancy_slots(self.members[mid], start_time, end_time) for mid in required_members
        ]
        
        allowed: List[bool] = []
        for i in range(total_slots):
            ok = True
            for slots in member_slots:
                if slots[i] not in ('NONE'):
                    ok = False
                    break
            allowed.append(ok)
        
        available_times: List[int] = []
        consecutive = 0
        for i, ok in enumerate(allowed):
            if ok:
                consecutive += 1
            else:
                consecutive = 0
            if consecutive >= duration:
                available_times.append(start_time + i - duration + 1)
        
        available_times = [t for t in available_times if t >= start and t + duration <= end]
        return available_times

    def generate_collaborative_duty_times(
        self, 
        duration: int
    ) -> List[int]:
        if not self.members:
            raise ValueError("The team has no members; add members first")

        
        key = list(self.members.keys())[0]
        start_time = self.members[key].schedule.start_time
        end_time = self.members[key].schedule.end_time
        week_day = self.members[key].schedule.week_day
        time_unit = self.members[key].schedule.time_unit

        if time_unit == 'hours':
            factor = 1
        elif time_unit.startswith('minutes_'):
            factor = 60 // int(time_unit.split('_')[1])
        else:
            raise ValueError(f"Unsupported time unit: {time_unit}")
        unit_per_day = 24 * factor
        day_count = (end_time - start_time) // unit_per_day 
        
        def build_occupancy_slots(member: TeamMember, start: int, end: int) -> List[str]:
            slots = ['NONE'] * (end - start)
            sched = member.schedule
            if not sched:
                return slots
            for act in sched.activities:
                duration = act.get('duration', '0:00').split('-')
                act_start = max(sched._reverse_format_time(duration[0], act.get('date', 0)), start)
                act_end = min(sched._reverse_format_time(duration[1], act.get('date', 0)), end)
                if act_end <= act_start:
                    act_end += unit_per_day
                atype = 'BUSY'
                for t in range(act_start, act_end):
                    idx = t - start
                    if atype == 'BUSY':
                        slots[idx] = 'BUSY'
                    else:
                        slots[idx] = 'NONE'
            return slots
        
        member_slots: Dict[str, List[str]] = {
            mid.member_id: build_occupancy_slots(mid, start_time, end_time) for mid in list(self.members.values())
        }


        free_ids = []
        free_times = []
        for unit in range(unit_per_day - duration):
            ok = True
            week_ids = []
            for day in range(day_count):
                day_ids = []
                for id, slots in member_slots.items():
                    day_ids.append(id)
                    for t in range(duration):
                        if slots[unit + day * unit_per_day + t] not in ('NONE'):
                            day_ids.remove(id)
                            break
                if len(day_ids) == 0:
                    ok = False
                    break
                week_ids.append(day_ids)
            if ok:
                free_ids.append(week_ids)
                free_times.append(unit)

        return free_times, free_ids

def main():
    team = TeamGenerator("Development team")
    
    team.add_member("Zhang San")
    team.add_member("Li Si")
    team.add_member("Wang Wu")
    
    rest_times_hours = {
        'breakfast': (7, 8),
        'lunch': (12, 13),
        'dinner': (18, 19),
        'sleep': (23, 7)
    }
    
    team.generate_random_schedules(
        start_time=0,
        end_time=168,
        time_unit='hours',
        rest_times=rest_times_hours,
        variation_level=0.5
    )
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    team_json_path = os.path.join(output_dir, f"team_schedule_{timestamp}.json")
    team.to_json(team_json_path)
    print(f"Team schedule saved to: {team_json_path}")
    
    meeting_times = team.generate_meeting_times(duration=2)
    if meeting_times:
        print(f"Found {len(meeting_times)} feasible 2-hour meeting slots")
        print(f"Recommended: a 2-hour meeting starting at hour {meeting_times[0]}")
    else:
        print("No meeting time found when all members are available")

if __name__ == "__main__":
    main()