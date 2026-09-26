import random
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(current_dir))

from activity import Activity, ActivityType
from schedule import Schedule

class ScheduleGeneratorBase:
    
    def __init__(self, start_time: int, end_time: int, week_day: int = 7):
        self.start_time = start_time
        self.end_time = end_time
        self.week_day = week_day
        self.time_unit = None

    
    def generate(self, rest_times: Optional[Dict] = None,
                descriptions_busy: List[str] = ["work", "study", "meeting", "exercise", "shopping", "reading", "watch movie", "do housework"],
                member_id: int = 0,
                member_name: str = "Member0",
                busy_ratio: float = 0.8) -> Schedule:
        schedule = Schedule(self.start_time, self.end_time, self.time_unit, member_id, member_name, self.week_day)
        
        default_rest_times = self._get_default_rest_times()
        
        # if rest_times:
        #     default_rest_times = self._validate_rest_times(default_rest_times, rest_times)
            
        default_rest_times = rest_times
        
        time_slots = list(range(self.start_time, self.end_time))
        
        self._schedule_meals_first(schedule, default_rest_times, time_slots)
        
        self._schedule_sleep_time(schedule, default_rest_times, time_slots)
        
        actual_busy_ratio = self._fill_remaining_slots(schedule, time_slots, descriptions_busy, busy_ratio)
        
        schedule.busy_ratio = actual_busy_ratio
        
        return schedule
    
    def _get_default_rest_times(self) -> Dict:
        raise NotImplementedError("Subclasses must implement this method")
    
    def _validate_rest_times(self, default_rest_times: Dict, rest_times: Dict) -> Dict:
        raise NotImplementedError("Subclasses must implement this method")
    
    def _schedule_rest_times(self, schedule: Schedule, rest_times: Dict, time_slots: List[int]):
        raise NotImplementedError("Subclasses must implement this method")
    
    def _schedule_meals_first(self, schedule: Schedule, rest_times: Dict, time_slots: List[int]):
        raise NotImplementedError("Subclasses must implement this method")
    
    def _schedule_sleep_time(self, schedule: Schedule, rest_times: Dict, time_slots: List[int]):
        raise NotImplementedError("Subclasses must implement this method")
    
    def _fill_remaining_slots(self, schedule: Schedule, time_slots: List[int], 
                           descriptions_busy: List[str], busy_ratio: float = 0.8) -> float:
        total_slots = len(time_slots)
        busy_slots_count = 0
        schedule.total_slots = total_slots
        random.shuffle(time_slots)
        while time_slots:
            current_busy_ratio = busy_slots_count / total_slots if total_slots > 0 else 0
            
            if current_busy_ratio >= busy_ratio:
                break
                
            current_slot = time_slots[0]
            
            remaining_busy_needed = busy_ratio * total_slots - busy_slots_count
            remaining_slots = len(time_slots)
            
            if remaining_busy_needed / remaining_slots > 0.5 or random.random() < 0.7:
                activity_type = ActivityType.BUSY
                description = f"Busy: {random.choice(descriptions_busy)}"
                busy_slots_count += 1
            else:
                time_slots.remove(current_slot)
                continue
            
            duration = min(random.randint(1, 4), len(time_slots))
            
            consecutive_slots = self._get_consecutive_slots(current_slot, duration, time_slots)
            
            if consecutive_slots:
                start_slot = consecutive_slots[0]
                end_slot = consecutive_slots[-1] + 1
                
                activity_obj = Activity.create_activity(
                    start_time=start_slot,
                    end_time=end_slot,
                    activity_type=activity_type,
                    description=description
                )
                activity_dict = vars(activity_obj)
                if self.time_unit in ['hours', 'minutes_15']:
                    activity_dict['date'] = (start_slot // 24) + 1
                    activity_dict['week_id'] = ((start_slot // 24) // self.week_day) + 1
                    activity_dict['time_of_day'] = self._get_time_of_day(start_slot % 24)
                elif self.time_unit == 'days':
                    activity_dict['date'] = start_slot + 1
                    activity_dict['week_id'] = (start_slot // self.week_day) + 1
                    activity_dict['time_of_day'] = "all_day"
                schedule.activities.append(activity_dict)
                
                for slot in consecutive_slots:
                    if slot in time_slots:
                        time_slots.remove(slot)
                        busy_slots_count += 1
            else:
                time_slots.remove(current_slot)
        
        actual_busy_ratio = busy_slots_count / total_slots if total_slots > 0 else 0
        return actual_busy_ratio
    
    def _get_consecutive_slots(self, start_slot: int, duration: int, time_slots: List[int]) -> List[int]:
        consecutive_slots = []
        current_check = start_slot
        
        for i in range(duration):
            if current_check in time_slots and current_check < self.end_time:
                consecutive_slots.append(current_check)
                current_check += 1
            else:
                break
                
        return consecutive_slots


class MinuteScheduleGeneratorBase(ScheduleGeneratorBase):
    
    def __init__(self, start_time: int, end_time: int, week_day: int = 7):
        super().__init__(start_time, end_time, week_day)
        self.time_factor = None
        self.minute_factor = None
    
    def _get_default_rest_times(self) -> Dict:
        return {
            'breakfast': (7, 8),
            'lunch': (12, 14),
            'dinner': (18, 20),
            'sleep': (23, 7)
        }
    
    def _validate_rest_times(self, default_rest_times: Dict, rest_times: Dict) -> Dict:
        for key, value in rest_times.items():
            if key != 'sleep':
                start_time_meal, end_time_meal = value
                
                duration = end_time_meal - start_time_meal
                if start_time_meal > end_time_meal:
                    duration = 24 - start_time_meal + end_time_meal
                
                min_duration = self._get_min_meal_duration()
                
                if duration < min_duration:
                    print(f"Warning: {key} duration is less than half an hour; adjusted automatically")
                    end_time_meal = (start_time_meal + min_duration) % 24
                    value = (start_time_meal, end_time_meal)
            
            elif key == 'sleep':
                start_time_sleep, end_time_sleep = value
                
                duration = 0
                if start_time_sleep > end_time_sleep:
                    duration = 24 - start_time_sleep + end_time_sleep
                else:
                    duration = end_time_sleep - start_time_sleep
                
                min_sleep_duration = self._get_min_sleep_duration()
                
                if duration < min_sleep_duration:
                    print(f"Warning: Sleep duration is less than 6 hours; adjusted automatically")
                    hours_to_add = self._convert_to_hours(min_sleep_duration)
                    end_time_sleep = (start_time_sleep + hours_to_add) % 24
                    value = (start_time_sleep, end_time_sleep)
            
            default_rest_times[key] = value
        
        return default_rest_times
    
    def _get_min_meal_duration(self) -> int:
        raise NotImplementedError("Subclasses must implement this method")
    
    def _get_min_sleep_duration(self) -> int:
        raise NotImplementedError("Subclasses must implement this method")
    
    def _convert_to_hours(self, time_units: int) -> float:
        raise NotImplementedError("Subclasses must implement this method")
    
    def _get_time_of_day(self, hour_time: int) -> str:
        hour = hour_time % 24
        if 7 <= hour < 12:
            return "morning"
        elif 14 <= hour < 18:
            return "afternoon"
        elif 20 <= hour < 24:
            return "evening"
        else:
            return "night"
    
    def _schedule_rest_times(self, schedule: Schedule, rest_times: Dict, time_slots: List[int]):
        hours_per_day = 24 * self.time_factor
        
        sleep_start_hour, sleep_end_hour = rest_times['sleep']
        sleep_start_unit = sleep_start_hour
        sleep_end_unit = sleep_end_hour
        
        days = (self.end_time - self.start_time) // hours_per_day
        
        self._schedule_morning_sleep(schedule, days, hours_per_day, sleep_end_unit, time_slots)
        
        self._schedule_night_sleep(schedule, days, hours_per_day, sleep_start_unit, time_slots)
        
        self._schedule_other_rest_times(schedule, days, hours_per_day, rest_times, time_slots)
    
    def _schedule_meals_first(self, schedule: Schedule, rest_times: Dict, time_slots: List[int]):
        hours_per_day = 24 * self.time_factor
        days = (self.end_time - self.start_time) // hours_per_day
        
        meal_rest_times = {k: v for k, v in rest_times.items() if k != 'sleep'}
        self._schedule_other_rest_times(schedule, days, hours_per_day, meal_rest_times, time_slots)
    
    def _schedule_sleep_time(self, schedule: Schedule, rest_times: Dict, time_slots: List[int]):
        hours_per_day = 24 * self.time_factor
        
        sleep_start_hour, sleep_end_hour = rest_times['sleep']
        sleep_start_unit = sleep_start_hour
        sleep_end_unit = sleep_end_hour
        
        days = (self.end_time - self.start_time) // hours_per_day
        
        self._schedule_morning_sleep(schedule, days, hours_per_day, sleep_end_unit, time_slots)
        
        if sleep_start_hour != 0:
            self._schedule_night_sleep(schedule, days, hours_per_day, sleep_start_unit, time_slots)
    
    def _schedule_morning_sleep(self, schedule: Schedule, days: int, hours_per_day: int, sleep_end_unit: int, time_slots: List[int]):
        for day in range(days + 1):
            day_start = self.start_time + day * hours_per_day
            
            if day_start >= self.end_time:
                break
            
            morning_sleep_end = day_start + sleep_end_unit
            
            if morning_sleep_end > day_start and day_start < self.end_time:
                min_start = day_start
                max_end = min(morning_sleep_end, self.end_time)
                
                activity_obj = Activity.create_activity(
                    start_time=min_start,
                    end_time=max_end,
                    activity_type=ActivityType.REST,
                    description="Rest: sleep"
                )
                activity_dict = vars(activity_obj)
                activity_dict['date'] = (min_start // hours_per_day) + 1
                activity_dict['week_id'] = ((min_start // hours_per_day) // self.week_day) + 1
                activity_dict['time_of_day'] = self._get_time_of_day(min_start % hours_per_day)
                schedule.activities.append(activity_dict)
                
                for t in range(int(min_start), int(max_end)):
                    if t in time_slots:
                        time_slots.remove(t)
    
    def _schedule_night_sleep(self, schedule: Schedule, days: int, hours_per_day: int, sleep_start_unit: int, time_slots: List[int]):
        for day in range(days + 1):
            day_start = self.start_time + day * hours_per_day
            
            if day_start >= self.end_time:
                break
            
            night_sleep_start = day_start + sleep_start_unit
            night_sleep_end = day_start + hours_per_day
            
            if night_sleep_start < self.end_time:
                min_start = max(night_sleep_start, self.start_time)
                max_end = min(night_sleep_end, self.end_time)
                
                if min_start < max_end:
                    activity_obj = Activity.create_activity(
                        start_time=min_start,
                        end_time=max_end,
                        activity_type=ActivityType.REST,
                        description="Rest: sleep"
                    )
                    activity_dict = vars(activity_obj)
                    activity_dict['date'] = (min_start // hours_per_day) + 1
                    activity_dict['week_id'] = ((min_start // hours_per_day) // self.week_day) + 1
                    activity_dict['time_of_day'] = self._get_time_of_day(min_start % hours_per_day)
                    schedule.activities.append(activity_dict)
                    
                    for t in range(int(min_start), int(max_end)):
                        if t in time_slots:
                            time_slots.remove(t)
    
    def _schedule_other_rest_times(self, schedule: Schedule, days: int, hours_per_day: int, rest_times: Dict, time_slots: List[int]):
        for day in range(days + 1):
            day_start = self.start_time + day * hours_per_day
            
            if day_start >= self.end_time:
                break
                
            for rest_name, (rest_start_hour, rest_end_hour) in rest_times.items():
                if rest_name == 'sleep':
                    continue
                
                rest_start_unit = rest_start_hour
                rest_end_unit = rest_end_hour 
                
                current_start = day_start + rest_start_unit
                current_end = day_start + rest_end_unit
                
                if current_start < self.end_time and current_end > self.start_time:
                    min_start = max(current_start, self.start_time)
                    max_end = min(current_end, self.end_time)
                    
                    activity_obj = Activity.create_activity(
                        start_time=min_start,
                        end_time=max_end,
                        activity_type=ActivityType.REST,
                        description=f"Rest: {rest_name}"
                    )
                        
                    activity_dict = vars(activity_obj)
                    activity_dict['date'] = (min_start // hours_per_day) + 1
                    activity_dict['week_id'] = ((min_start // hours_per_day) // self.week_day) + 1
                    activity_dict['time_of_day'] = self._get_time_of_day((min_start % hours_per_day) // self.time_factor)
                    schedule.activities.append(activity_dict)
                        
                    for t in range(int(min_start), int(max_end)):
                        if t in time_slots:
                            time_slots.remove(t)
    
    def _get_consecutive_slots(self, start_slot: int, duration: int, time_slots: List[int]) -> List[int]:
        consecutive_slots = []
        current_check = start_slot
        
        for i in range(duration):
            if current_check in time_slots and current_check < self.end_time:
                consecutive_slots.append(current_check)
                if i > 0:
                    units_per_day = 24 * self.time_factor
                        
                    prev_day = (consecutive_slots[i-1] // units_per_day)
                    curr_day = (current_check // units_per_day)
                    if prev_day != curr_day:
                        break
                current_check += 1
            else:
                break
                
        return consecutive_slots


class Minutes10ScheduleGenerator(MinuteScheduleGeneratorBase):
    
    def __init__(self, start_time: int, end_time: int, week_day: int = 7):
        super().__init__(start_time, end_time, week_day)
        self.time_unit = 'minutes_10'
        self.time_factor = 6
    
    def _get_min_meal_duration(self) -> int:
        return 3
    
    def _get_min_sleep_duration(self) -> int:
        return 36
    
    def _convert_to_hours(self, time_units: int) -> float:
        return time_units * 10 / 60


class Minutes15ScheduleGenerator(MinuteScheduleGeneratorBase):
    
    def __init__(self, start_time: int, end_time: int, week_day: int = 7):
        super().__init__(start_time, end_time, week_day)
        self.time_unit = 'minutes_15'
        self.time_factor = 4
    
    def _get_min_meal_duration(self) -> int:
        return 2
    
    def _get_min_sleep_duration(self) -> int:
        return 24
    
    def _convert_to_hours(self, time_units: int) -> float:
        return time_units * 15 / 60
    
    def _fill_remaining_slots(self, schedule: Schedule, time_slots: List[int], 
                           descriptions_busy: List[str], busy_ratio: float = 0.8) -> float:
        total_slots = len(time_slots)
        busy_slots_count = 0
        schedule.total_slots = total_slots
        random.shuffle(time_slots)
        
        while time_slots:
            current_slot = time_slots[0]
            
            current_busy_ratio = busy_slots_count / total_slots if total_slots > 0 else 0
            
            if current_busy_ratio >= busy_ratio:
                break
            
            day_of_week = (current_slot // 96) % self.week_day
            if day_of_week >= 5:
                activity_obj = Activity.create_activity(
                    start_time=current_slot,
                    end_time=current_slot + 1,
                    activity_type=ActivityType.REST,
                    description="Rest: weekend"
                )
                activity_dict = vars(activity_obj)
                activity_dict['date'] = (current_slot // 96) + 1
                activity_dict['week_id'] = ((current_slot // 96) // self.week_day) + 1
                hour_of_day = (current_slot % 96) // 4
                activity_dict['time_of_day'] = self._get_time_of_day(hour_of_day)
                schedule.activities.append(activity_dict)
                time_slots.remove(current_slot)
                continue
            
            max_duration = min(4, len(time_slots))
            duration = random.randint(1, max_duration)
            
            consecutive_slots = self._get_consecutive_slots(current_slot, duration, time_slots)
            
            if not consecutive_slots:
                time_slots.remove(current_slot)
                continue
            
            start_time = consecutive_slots[0]
            end_time = consecutive_slots[-1] + 1
            
            if random.random() < 0.8:
                description_busy = random.choice(descriptions_busy)
                description = f"Busy: {description_busy}"
                activity_type = ActivityType.BUSY
                busy_slots_count += len(consecutive_slots)
            else:
                for t in consecutive_slots:
                    if t in time_slots:
                        time_slots.remove(t)
                continue
            
            activity_obj = Activity.create_activity(
                start_time=start_time,
                end_time=end_time,
                activity_type=activity_type,
                description=description
            )
            
            activity_dict = vars(activity_obj)
            activity_dict['date'] = (start_time // 96) + 1
            activity_dict['week_id'] = ((start_time // 96) // self.week_day) + 1
            hour_of_day = (start_time % 96) // 4
            activity_dict['time_of_day'] = self._get_time_of_day(hour_of_day)
            
            schedule.activities.append(activity_dict)
            
            for t in consecutive_slots:
                if t in time_slots:
                    time_slots.remove(t)
        
        return busy_slots_count / total_slots if total_slots > 0 else 0


class MinutesScheduleGenerator(MinuteScheduleGeneratorBase):
    
    def __init__(self, start_time: int, end_time: int, week_day: int = 7, minutes_unit: int = 15):
        super().__init__(start_time, end_time, week_day)
        self.time_unit = f'minutes_{minutes_unit}'
        self.time_factor = 60 // minutes_unit
    
    def _get_min_meal_duration(self) -> int:
        return int(0.5 * self.time_factor)
    
    def _get_min_sleep_duration(self) -> int:
        return int(6 * self.time_factor)
    
    def _convert_to_hours(self, time_units: int) -> float:
        return time_units / self.time_factor
    
    def _fill_remaining_slots(self, schedule: Schedule, time_slots: List[int], 
                           descriptions_busy: List[str], busy_ratio: float = 0.8) -> float:
        unit_per_day = self.time_factor * 24
        total_slots = len(time_slots)
        busy_slots_count = 0
        schedule.total_slots = total_slots
        random.shuffle(time_slots)
        
        while time_slots:
            current_slot = time_slots[0]
            
            current_busy_ratio = busy_slots_count / total_slots if total_slots > 0 else 0
            
            if current_busy_ratio >= busy_ratio:
                break
            
            day_of_week = (current_slot // unit_per_day) % self.week_day
            if day_of_week >= 5:
                activity_obj = Activity.create_activity(
                    start_time=current_slot,
                    end_time=current_slot + 1,
                    activity_type=ActivityType.REST,
                    description="Rest: weekend"
                )
                activity_dict = vars(activity_obj)
                activity_dict['date'] = (current_slot // unit_per_day) + 1
                activity_dict['week_id'] = ((current_slot // unit_per_day) // self.week_day) + 1
                hour_of_day = (current_slot % unit_per_day) // self.time_factor
                activity_dict['time_of_day'] = self._get_time_of_day(hour_of_day)
                schedule.activities.append(activity_dict)
                time_slots.remove(current_slot)
                continue
            
            half_hour_units = max(1, int(self.time_factor * 0.5))
            max_duration = min(half_hour_units, len(time_slots))
            duration = random.randint(1, max_duration)
            
            consecutive_slots = self._get_consecutive_slots(current_slot, duration, time_slots)
            
            if not consecutive_slots:
                time_slots.remove(current_slot)
                continue
            
            start_time = consecutive_slots[0]
            end_time = consecutive_slots[-1] + 1
            
            if random.random() < 0.8:
                description_busy = random.choice(descriptions_busy)
                description = f"Busy: {description_busy}"
                activity_type = ActivityType.BUSY
                busy_slots_count += len(consecutive_slots)
            else:
                for t in consecutive_slots:
                    if t in time_slots:
                        time_slots.remove(t)
                continue
            
            activity_obj = Activity.create_activity(
                start_time=start_time,
                end_time=end_time,
                activity_type=activity_type,
                description=description
            )
            
            activity_dict = vars(activity_obj)
            activity_dict['date'] = (start_time // unit_per_day) + 1
            activity_dict['week_id'] = ((start_time // unit_per_day) // self.week_day) + 1
            hour_of_day = (start_time % unit_per_day) // self.time_factor
            activity_dict['time_of_day'] = self._get_time_of_day(hour_of_day)
            
            schedule.activities.append(activity_dict)
            
            for t in consecutive_slots:
                if t in time_slots:
                    time_slots.remove(t)
        
        return busy_slots_count / total_slots if total_slots > 0 else 0


class HoursScheduleGenerator(MinuteScheduleGeneratorBase):
    
    def __init__(self, start_time: int, end_time: int, week_day: int = 7):
        super().__init__(start_time, end_time, week_day)
        self.time_unit = 'hours'
        self.time_factor = 1
    
    def _get_min_meal_duration(self) -> int:
        return 1
    
    def _get_min_sleep_duration(self) -> int:
        return 6
    
    def _convert_to_hours(self, time_units: int) -> float:
        return time_units
    
    def _fill_remaining_slots(self, schedule: Schedule, time_slots: List[int], 
                           descriptions_busy: List[str], busy_ratio: float = 0.8) -> float:
        total_slots = len(time_slots)
        busy_slots_count = 0
        schedule.total_slots = total_slots
        random.shuffle(time_slots)
        
        while time_slots:
            current_slot = time_slots[0]
            
            current_busy_ratio = busy_slots_count / total_slots if total_slots > 0 else 0

            hour_of_day = current_slot % 24
            
            if current_busy_ratio >= busy_ratio:
                break
            
            day_of_week = (current_slot // 24) % self.week_day
            if day_of_week >= 5:
                activity_obj = Activity.create_activity(
                    start_time=current_slot,
                    end_time=current_slot + 1,
                    activity_type=ActivityType.REST,
                    description="Rest: weekend"
             )
                activity_dict = vars(activity_obj)
                activity_dict['date'] = (current_slot // 24) + 1
                activity_dict['week_id'] = ((current_slot // 24) // self.week_day) + 1
                activity_dict['time_of_day'] = self._get_time_of_day(current_slot % 24)
                schedule.activities.append(activity_dict)
                time_slots.remove(current_slot)
                continue
            
            remaining_busy_needed = busy_ratio * total_slots - busy_slots_count
            remaining_slots = len(time_slots)
            
            if remaining_busy_needed / remaining_slots > 0.5 or random.random() < 0.7:
                activity_type = ActivityType.BUSY
                description = f"Busy: {random.choice(descriptions_busy)}"
            else:
                time_slots.remove(current_slot)
                continue
            
            duration = min(random.randint(1, 4), len(time_slots))
            
            consecutive_slots = self._get_consecutive_slots(current_slot, duration, time_slots)
            
            if consecutive_slots:
                start_slot = consecutive_slots[0]
                end_slot = consecutive_slots[-1] + 1
                
                activity_obj = Activity.create_activity(
                    start_time=start_slot,
                    end_time=end_slot,
                    activity_type=activity_type,
                    description=description
                )
                activity_dict = vars(activity_obj)
                activity_dict['date'] = (start_slot // 24) + 1
                activity_dict['week_id'] = ((start_slot // 24) // self.week_day) + 1
                activity_dict['time_of_day'] = self._get_time_of_day(start_slot % 24)
                schedule.activities.append(activity_dict)
                
                for slot in consecutive_slots:
                    if slot in time_slots:
                        time_slots.remove(slot)
                        busy_slots_count += 1
            else:
                time_slots.remove(current_slot)
        
        actual_busy_ratio = busy_slots_count / total_slots if total_slots > 0 else 0
        return actual_busy_ratio


class DaysScheduleGenerator(ScheduleGeneratorBase):
    
    def __init__(self, start_time: int, end_time: int):
        super().__init__(start_time, end_time)
        self.time_unit = 'days'
    
    def _get_default_rest_times(self) -> Dict:
        return {
            'weekend': [5, 6]
        }
    
    def _validate_rest_times(self, default_rest_times: Dict, rest_times: Dict) -> Dict:
        if 'weekend' in rest_times:
            default_rest_times['weekend'] = rest_times['weekend']
        return default_rest_times
    
    # def _schedule_rest_times(self, schedule: Schedule, rest_times: Dict, time_slots: List[int]):
    #     total_days = self.end_time - self.start_time
        
    #     day = 0
    #     while day < total_days:
    #         current_day = self.start_time + day
            
    #         if day_of_week in rest_times['weekend']:
    #             consecutive_days = 1
    #             next_day = current_day + 1
    #             while (next_day < self.end_time and 
    #                   next_day - self.start_time < total_days and
    #                   (next_day % 7) in rest_times['weekend']):
    #                 consecutive_days += 1
    #                 next_day += 1
                
    #             activity_obj = Activity.create_activity(
    #                 start_time=current_day,
    #                 activity_type=ActivityType.REST,
    #                 description="Rest: weekend"
    #             )
    #             activity_dict = vars(activity_obj)
    #             activity_dict['time_of_day'] = "all_day"
    #             schedule.activities.append(activity_dict)
                
    #             for d in range(consecutive_days):
    #                 if current_day + d in time_slots:
    #                     time_slots.remove(current_day + d)
                
    #             day += consecutive_days
    #         else:
    #             day += 1


def create_schedule_generator(time_unit: str, start_time: int, end_time: int, week_day: int = 7, minutes_unit: int = 15) -> ScheduleGeneratorBase:
    if time_unit == 'minutes':
        return MinutesScheduleGenerator(start_time, end_time, week_day, minutes_unit)
    elif time_unit == 'hours':
        return HoursScheduleGenerator(start_time, end_time, week_day)
    elif time_unit == 'days':
        return DaysScheduleGenerator(start_time, end_time, week_day)
    else:
        raise ValueError(f"Unsupported time unit: {time_unit}")
