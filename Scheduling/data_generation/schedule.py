import activity
import json
import random
from typing import Dict, List, Tuple, Optional
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

CHINESE_TO_ENGLISH_TRANSLATION = {
    "运动": "exercise",
    "学习": "study", 
    "看电影": "watch movie",
    "工作": "work",
    "做家务": "do housework",
    "会议": "meeting",
    "购物": "shopping",
    "阅读": "reading",
    "休闲": "leisure",
    "娱乐": "entertainment",
    "放松": "relaxation",
    "社交活动": "social activity"
}
class Schedule:
    def __init__(self, start_time: int, end_time: int, time_unit: str, member_id: int = 0, member_name: str = "Member0", week_day: int = 7):
        self.start_time = start_time
        self.end_time = end_time
        self.time_unit = time_unit
        self.member_id = member_id
        self.member_name = member_name
        self.week_day = week_day
        self.activities = []
        self.tags = []
        self.total_slots = 0

    def __repr__(self):
        return (f"Schedule(start_time={self.start_time}, end_time={self.end_time}, "
                f"time_unit={self.time_unit}, activities={self.activities}, tags={self.tags})")
    
    def add_tag(self, tag_type: str, tag_value):
        if tag_type not in ['week_id', 'day_of_week', 'time_of_day']:
            raise ValueError(f"不支持的tag类型: {tag_type}")
        self.tags.append({'type': tag_type, 'value': tag_value})
    
    def get_activities_in_time_range(self, start_time: int, end_time: int) -> List[Dict]:
        activities_in_range = []
        for activity in self.activities:
            act_start = activity['start_time']
            act_end = activity['end_time']
            if not (act_end <= start_time or act_start >= end_time):
                activities_in_range.append(activity)
        return activities_in_range

    def to_json(self, file_path: str, include_tags: bool = True):
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        
        activities_json = []
        for act in self.activities:
            act_copy = act.copy()
            if 'activity_type' in act_copy:
                del act_copy['activity_type']
            
            if self.time_unit == 'hours' or self.time_unit.startswith('minutes_'):
                if 'start_time' in act_copy:
                    act_copy['start_time'] = self._format_time(act_copy['start_time'])
                if 'end_time' in act_copy:
                    act_copy['end_time'] = self._format_time(act_copy['end_time'])
                act_copy['duration'] = act_copy['start_time'] + '-' + act_copy['end_time']
                del act_copy['start_time']
                del act_copy['end_time']
            
            if 'description' in act_copy:
                act_copy['description'] = self._translate_description_to_english(act_copy['description'])
            # if 'description' in act_copy:
            #     del act_copy['description']
            if 'time_of_day' in act_copy:
                del act_copy['time_of_day']

            if 'activity_id' in act_copy:
                del act_copy['activity_id']
            
            if 'date' in act_copy:
                act_copy['day_of_week'] = self._get_day_of_week(act_copy['date'])
            
            activities_json.append(act_copy)
        
        activities_json.sort(key=lambda x: (
            x.get('week_id', 0),
            x.get('date', 0),
            self._parse_time_for_sorting(x.get('duration', '0:00').split('-')[0])
        ))
        
        output_data = {
            'start_time': self.start_time,
            'end_time': self.end_time,
            'time_unit': self.time_unit,
            'week_day': self.week_day,
            'member_id': self.member_id,
            'member_name': self.member_name,
            'activities': activities_json
        }
        
        if include_tags and hasattr(self, 'tags') and self.tags:
            output_data['tags'] = self.tags
        
        with open(file_path, 'w') as f:
            json.dump(output_data, f, indent=4, ensure_ascii=False)
    
    def _format_time(self, time_value: int) -> str:
        if self.time_unit == 'hours':
            normalized_hour = time_value % 24
            return f"{normalized_hour}:00"
        elif self.time_unit.startswith('minutes_'):
            total_minutes = time_value * int(self.time_unit.split('_')[1])
            hours = (total_minutes // 60) % 24
            minutes = total_minutes % 60
            return f"{hours:02d}:{minutes:02d}"
        else:
            return str(time_value)

    def _reverse_format_time(self, time_value: str, date: int) -> int:
        if self.time_unit == 'hours':
            return int(time_value.split(':')[0]) + (date - 1) * 24
        elif self.time_unit.startswith('minutes_'):
            factor = 60 // int(self.time_unit.split('_')[1])
            return int(time_value.split(':')[0]) * factor + int(time_value.split(':')[1]) // int(self.time_unit.split('_')[1]) + (date - 1) * 24 * factor
        else:
            return int(time_value)

    def _unit_per_day(self) -> int:
        if self.time_unit == 'hours':
            return 24
        elif self.time_unit.startswith('minutes_'):
            factor = 60 // int(self.time_unit.split('_')[1])
            return 24 * factor
        else:
            return 24

    
    def _translate_description_to_english(self, description: str) -> str:
        if description.startswith("Busy: ") or description.startswith("Free: "):
            prefix, chinese_text = description.split(": ", 1)
            english_text = CHINESE_TO_ENGLISH_TRANSLATION.get(chinese_text, chinese_text)
            return f"{prefix}: {english_text}"
        else:
            english_text = CHINESE_TO_ENGLISH_TRANSLATION.get(description, description)
            if english_text != description:
                return english_text
            else:
                return description
    
    def _get_original_chinese_description(self, description: str) -> str:
        if description.startswith("Busy: ") or description.startswith("Free: "):
            prefix, english_text = description.split(": ", 1)
            for chinese, english in CHINESE_TO_ENGLISH_TRANSLATION.items():
                if english == english_text:
                    return f"{prefix}: {chinese}"
            return description
        return description
    
    def _get_day_of_week(self, date_num: int) -> str:
        days_of_week = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        return days_of_week[(date_num - 1) % self.week_day]
    
    def _parse_time_for_sorting(self, time_value) -> int:
        if isinstance(time_value, str) and ':' in time_value:
            try:
                hours, minutes = map(int, time_value.split(':'))
                return hours * 60 + minutes
            except (ValueError, AttributeError):
                return 0
        elif isinstance(time_value, (int, float)):
            return int(time_value)
        else:
            return 0

    @classmethod
    def from_json(cls, file_path: str):
        """Load the schedule from a JSON file."""
        with open(file_path, 'r') as f:
            data = json.load(f)
        member_id = data.get('member_id', 0)
        member_name = data.get('member_name', 'Member0')
        
        schedule = cls(data['start_time'], data['end_time'], data['time_unit'], member_id, member_name)
        schedule.activities = data['activities']
        return schedule
        
    @classmethod
    def from_random(cls, start_time: int, end_time: int, time_unit: str, 
                   rest_times: Optional[Dict] = None,
                   descriptions_busy: List[str] = ["工作", "学习", "会议", "运动", "购物", "阅读", "看电影", "做家务"],
                   descriptions_free: List[str] = ["休闲", "娱乐", "放松", "社交活动"],
                   member_id: int = 0,
                   member_name: str = "Member0") -> 'Schedule':

        from schedule_generator import create_schedule_generator

        generator = create_schedule_generator(time_unit, start_time, end_time)
        
        return generator.generate(rest_times, descriptions_busy, member_id, member_name)

    def get_activity_at_time(self, time_point: int) -> Optional[Dict]:
        if time_point < self.start_time or time_point >= self.end_time:
            return None
            
        for activity_data in self.activities:
            if activity_data['start_time'] <= time_point < activity_data['end_time']:
                return activity_data
                
        return None

    def to_excel(self, file_path: str, start_date: str = None):
        if not file_path.endswith('.xlsx'):
            file_path += '.xlsx'
            
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
            
        if start_date is None:
            start_date = datetime.now().strftime('%Y-%m-%d')
            
        start_datetime = datetime.strptime(start_date, '%Y-%m-%d')
        
        if self.time_unit == 'hours' or (isinstance(self.time_unit, str) and self.time_unit.startswith('minutes_')):
            self._create_hourly_excel(file_path, start_datetime)
        else:
            raise ValueError(f"不支持的时间单位: {self.time_unit}")
            
        print(f"日程表已保存至: {file_path}")
    
    def _create_hourly_excel(self, file_path: str, start_datetime: datetime):
        if self.week_day > 7:
            raise ValueError(f"week_day不能大于7")
        if self.time_unit == 'hours':
            time_interval = 60
            time_format = '%H:00'
        else:
            try:
                mu = int(self.time_unit.split('_')[1])
            except Exception:
                raise ValueError(f"不支持的时间单位: {self.time_unit}")
            if mu <= 0 or 60 % mu != 0:
                raise ValueError(f"分钟粒度必须为60的约数，当前: {mu}")
            time_interval = mu
            time_format = '%H:%M'
        
        if self.time_unit == 'hours':
            hours_per_day = 24
            total_days = (self.end_time - self.start_time + hours_per_day - 1) // hours_per_day 
            hours_per_day = 24
        else:  # minutes
            minutes_per_day = 24 * 60
            total_days = ((self.end_time - self.start_time) * time_interval + minutes_per_day - 1) // minutes_per_day
            hours_per_day = 24 * 60 // time_interval
        
        if self.time_unit == 'hours':
            time_labels = [f"{(self.start_time + i) % hours_per_day:02d}:00" for i in range(hours_per_day)]
        else:
            time_labels = []
            for i in range(hours_per_day):
                hour = (self.start_time + i) * time_interval // 60 % 24
                minute = (self.start_time + i) * time_interval % 60
                time_labels.append(f"{hour:02d}:{minute:02d}")
                
        day_labels = []
        start_day_index = start_datetime.weekday()
        for i in range(total_days):
            weekday_index = (start_day_index + i) % self.week_day
            week_count = i // self.week_day
            day_of_week = ['星期一', '星期二', '星期三', '星期四', '星期五', '星期六', '星期日'][weekday_index]
            day = i + week_count*(7-self.week_day)+1
            day_labels.append(f"x月{day}日 {day_of_week}")   

        
        df = pd.DataFrame(index=time_labels, columns=day_labels)
        
        merge_info = {}
        
        for activity_data in self.activities:
            start = activity_data['start_time']
            end = activity_data['end_time']
            activity_type = activity_data['activity_type']
            description = activity_data['description']
            activity_id = activity_data['activity_id']
            
            start_day_idx, start_time_idx = 0, 0
            if self.time_unit == 'hours':
                start_day_idx = start // hours_per_day
                start_time_idx = start % hours_per_day
            else:  # minutes
                start_day_idx = start * time_interval // (24 * 60)
                start_time_idx = (start * time_interval) % (24 * 60) // time_interval
            
            duration = end - start
            
            activity_type_str = str(activity_type) if hasattr(activity_type, 'value') else str(activity_type)
            
            original_description = self._get_original_chinese_description(description)
            
            if "REST" in activity_type_str:
                content = f"休息: {original_description.replace('Rest: ', '')}"
            elif "BUSY" in activity_type_str:
                content = original_description.replace('Busy: ', '')
            elif "FREE" in activity_type_str:
                content = f"空闲: {original_description.replace('Free: ', '')}"
            else:
                content = original_description
            
            remaining_duration = duration
            current_day_idx = start_day_idx
            current_time_idx = start_time_idx
            
            while remaining_duration > 0 and current_day_idx < len(day_labels):
                day_remaining = hours_per_day - current_time_idx
                process_duration = min(day_remaining, remaining_duration)
                
                if 0 <= current_day_idx < len(day_labels) and 0 <= current_time_idx < len(time_labels):
                    day_label = day_labels[current_day_idx]
                    time_label = time_labels[current_time_idx]
                    
                    merge_info[(current_day_idx, current_time_idx)] = (process_duration, content, activity_id)
                
                remaining_duration -= process_duration
                current_time_idx = (current_time_idx + process_duration) % hours_per_day
                
                if current_time_idx == 0:
                    current_day_idx += 1

        writer = pd.ExcelWriter(file_path, engine='openpyxl')
        df.to_excel(writer, sheet_name='日程表')
        
        workbook = writer.book
        worksheet = writer.sheets['日程表']
        
        for column in worksheet.columns:
            max_length = 0
            column_name = column[0].column_letter
            for cell in column:
                if cell.value:
                    try:
                        if len(str(cell.value)) > max_length:
                            max_length = len(str(cell.value))
                    except:
                        pass
            adjusted_width = (max_length + 2)
            worksheet.column_dimensions[column_name].width = adjusted_width
        
        row_offset = 1
        col_offset = 1
        
        processed_cells = set()
        
        for (day_idx, time_idx), (duration, content, activity_id) in merge_info.items():
            cell_key = (day_idx, time_idx)
            if cell_key in processed_cells:
                continue
                
            row = time_idx + row_offset + 1
            col = day_idx + col_offset + 1
            
            cell = worksheet.cell(row=row, column=col, value=content)
            
            if duration > 1:
                can_merge = True
                for i in range(1, duration):
                    next_time_idx = (time_idx + i) % hours_per_day
                    next_day_idx = day_idx + ((time_idx + i) // hours_per_day)
                    next_cell_key = (next_day_idx, next_time_idx)
                    
                    if next_cell_key in merge_info and merge_info[next_cell_key][2] != activity_id:
                        can_merge = False
                        break
                
                if can_merge:
                    end_time_idx = time_idx + duration
                    if end_time_idx <= hours_per_day:
                        end_row = row + duration - 1
                        worksheet.merge_cells(start_row=row, start_column=col, end_row=end_row, end_column=col)
                        
                        for i in range(duration):
                            processed_cells.add((day_idx, (time_idx + i) % hours_per_day))
        
        writer.close()
    
