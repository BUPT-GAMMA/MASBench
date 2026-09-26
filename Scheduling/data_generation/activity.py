from enum import Enum
import json
from typing import Dict, List, Optional, Union

class ActivityType(Enum):
    BUSY = "BUSY"
    REST = "REST"

class Activity:
    _activity_id_counter = 0
    def __init__(self, start_time:int, end_time:int, activity_type: ActivityType, description:str = ""):
        """
        Initializes an Activity instance.
        :param start_time: The start time of the activity.
        :param end_time: The end time of the activity.
        :param activity_type: The type of the activity.
        :param description: A brief description of the activity.
        """
        self.activity_id = Activity._activity_id_counter
        Activity._activity_id_counter += 1
        self.start_time = start_time
        self.end_time = end_time
        self.activity_type = activity_type
        self.description = description

    def __repr__(self):
        return f"Activity(start_time={self.start_time}, end_time={self.end_time}, activity_type={self.activity_type}, description='{self.description}')"
    
    def __eq__(self, other):
        if not isinstance(other, Activity):
            return False
        return (self.start_time == other.start_time and
                self.end_time == other.end_time and
                self.activity_type == other.activity_type and
                self.description == other.description)

    @staticmethod
    def create_activity(start_time:int, end_time:int, activity_type: ActivityType, description:str = ""):
        """
        Creates an Activity instance.
        :param start_time: The start time of the activity.
        :param end_time: The end time of the activity.
        :param activity_type: The type of the activity.
        :param description: A brief description of the activity.
        :return: An Activity instance.
        """
        return Activity(start_time, end_time, activity_type, description)
    
    @staticmethod
    def load_from_json(json_file_path):
        activities = []
        activity_dict = {activity_type: [] for activity_type in ActivityType}
        
        try:
            with open(json_file_path, 'r', encoding='utf-8') as file:
                activities_data = json.load(file)
                
            Activity._activity_id_counter = 0
            
            for activity_data in activities_data:
                start_time = activity_data.get('start_time')
                end_time = activity_data.get('end_time')
                activity_type_str = activity_data.get('activity_type')
                description = activity_data.get('description', '')
                
                activity_type = None
                for type_enum in ActivityType:
                    if type_enum.value == activity_type_str:
                        activity_type = type_enum
                        break
                
                if activity_type is None:
                    print(f"Warning: Unknown activity type '{activity_type_str}'; skipping this activity")
                    continue
                    
                activity = Activity(start_time, end_time, activity_type, description)
                
                if activity.activity_id >= len(activities):
                    activities.extend([None] * (activity.activity_id - len(activities) + 1))
                activities[activity.activity_id] = activity
                
                activity_dict[activity_type].append(activity)
                
            return activities, activity_dict
            
        except FileNotFoundError:
            print(f"Error: File '{json_file_path}' not found")
            return [], {activity_type: [] for activity_type in ActivityType}
        except json.JSONDecodeError:
            print(f"Error: File '{json_file_path}' contains invalid JSON")
            return [], {activity_type: [] for activity_type in ActivityType}
        except Exception as e:
            print(f"Error loading activities: {str(e)}")
            return [], {activity_type: [] for activity_type in ActivityType}

    @staticmethod
    def save_to_json(activities, json_file_path):
        try:
            with open(json_file_path, 'w', encoding='utf-8') as file:
                activities_data = [activity.__dict__ for activity in activities]
                json.dump(activities_data, file, ensure_ascii=False, indent=4)
            print(f"Activities saved to '{json_file_path}'")
        except Exception as e:
            print(f"Error saving activities: {str(e)}")