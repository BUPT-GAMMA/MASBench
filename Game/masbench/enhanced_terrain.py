"""
增强的地形管理系统 - 统一管理地形和物品
基于现有的CapacityMesh进行扩展，确保向后兼容
"""

import numpy as np
from masbench.physics import CapacityMesh

class Item:
    """物品类，表示可放置在格子中的物品"""
    
    def __init__(self, item_type, quantity=1):
        print(f"DEBUG: 创建Item对象，类型: {item_type}, 数量: {quantity}")
        self.item_type = item_type  # 'wood', 'stone', 'sand', 'food'
        self.quantity = quantity
        self.score_value = self._get_score_value()
        print(f"DEBUG: Item创建完成，分数值: {self.score_value}")
    
    def _get_score_value(self):
        """根据物品类型返回分数值"""
        values = {'wood': 1, 'stone': 2, 'sand': 1, 'food': 1}
        return values.get(self.item_type, 0)
    
    def __repr__(self):
        return f"Item({self.item_type}:{self.quantity})"


class EnhancedCapacityMesh(CapacityMesh):
    """
    增强的CapacityMesh类，统一管理地形和物品
    继承自CapacityMesh确保物理引擎兼容性
    """
    
    # 地形类型配置 - 两层架构：地形层 + 物品层
    TERRAIN_CONFIG = {
        # 地形类型: (显示符号, 可通行, 可存储物品, 默认容量, 是否静态)
        'empty': ('.', True, True, 10, False),      # 空地 - 可通行，可存储物品
        'mountain': ('M', False, False, 0, True),   # 山 - 不可通行，不可存储
        'river': ('R', False, False, 0, True),       # 河 - 不可通行，不可存储
        'wall': ('W', False, False, 0, True),       # 墙 - 不可通行，不可存储
        'resource': ('r', True, True, 5, True),     # 资源地形 - 可通行，可存储，初始放置物品
        'table': ('T', True, True, 10, True),       # 工作台 - 可通行，可存储物品
        'forest': ('F', True, True, 3, True),       # 森林 - 可通行，可存储物品
        'grass': ('G', True, True, 2, True),        # 草地 - 可通行，可存储物品
    }
    
    def __init__(self, terrain_type, position, shape=None, capacity=None, name=None,
                 type_caps: dict | None = None,
                 per_type_default: int | None = None):
        """
        初始化增强的地形
        
        Args:
            terrain_type: 地形类型，如'empty', 'mountain'等
            position: 位置坐标 (y, x)
            shape: 形状数组，默认为1x1
            capacity: 容量，默认为配置中的默认值
            name: 名称，默认为地形类型的显示符号
        """
        print(f"DEBUG: 初始化EnhancedCapacityMesh，地形类型: {terrain_type}, 位置: {position}")
        
        # 获取地形配置
        if terrain_type not in self.TERRAIN_CONFIG:
            raise ValueError(f"未知的地形类型: {terrain_type}")
        
        config = self.TERRAIN_CONFIG[terrain_type]
        display_symbol, traversable, can_store_items, default_capacity, is_static = config
        
        # 设置默认值
        if shape is None:
            shape = np.array([[display_symbol]], dtype=str)
        if name is None:
            name = display_symbol
        if capacity is None:
            capacity = default_capacity
        
        print(f"DEBUG: 地形配置 - 符号: {display_symbol}, 可通行: {traversable}, 可存储: {can_store_items}, 容量: {capacity}")
        
        # 调用父类构造函数
        super().__init__(position, shape, is_static, name=name, capacity=capacity)
        
        # 扩展属性
        self.terrain_type = terrain_type
        self.traversable = traversable
        self.can_store_items = can_store_items
        self.items = []  # 物品列表
        self.display_symbol = display_symbol
        # Table 扩展：按类型容量（可选）与默认单类型容量（可选）
        self.capacity_total = int(getattr(self, 'capacity', 0))
        try:
            self.capacity_by_type = {str(k): int(v) for k, v in (type_caps or {}).items()} if type_caps else None
        except Exception:
            self.capacity_by_type = None
        try:
            self.per_type_default = int(per_type_default) if per_type_default is not None else None
        except Exception:
            self.per_type_default = None
        
        print(f"DEBUG: EnhancedCapacityMesh初始化完成，最终名称: {self.name}")
    
    def add_item(self, item_type, quantity=1):
        """向格子中添加物品"""
        print(f"DEBUG: 尝试添加物品，类型: {item_type}, 数量: {quantity}")
        
        if not self.can_store_items:
            print(f"DEBUG: 失败 - 地形 {self.terrain_type} 不能存储物品")
            return False
        
        # 检查容量：先类型后总量（仅当配置了类型容量时）
        total_quantity = sum(item.quantity for item in self.items)
        # 类型余量（可选）
        if self.capacity_by_type is not None or self.per_type_default is not None:
            cap_type = None
            if self.capacity_by_type and item_type in self.capacity_by_type:
                cap_type = int(self.capacity_by_type[item_type])
            elif self.per_type_default is not None:
                cap_type = int(self.per_type_default)
            if cap_type is not None:
                cur_type_q = sum(it.quantity for it in self.items if it.item_type == item_type)
                if cur_type_q + quantity > cap_type:
                    print(f"DEBUG: 失败 - 类型容量不足 {item_type}: {cur_type_q}+{quantity} > {cap_type}")
                    return False
        # 总余量
        if total_quantity + quantity > self.capacity:
            print(f"DEBUG: 失败 - 容量不足，当前: {total_quantity}, 尝试添加: {quantity}, 总容量: {self.capacity}")
            return False
        
        # 查找相同类型的物品
        for item in self.items:
            if item.item_type == item_type:
                item.quantity += quantity
                print(f"DEBUG: 成功 - 增加现有物品数量，新数量: {item.quantity}")
                return True
        
        # 添加新物品
        new_item = Item(item_type, quantity)
        self.items.append(new_item)
        print(f"DEBUG: 成功 - 添加新物品: {new_item}")
        return True

    # ===== Table容量辅助：查询剩余 =====
    def get_remaining_total(self) -> int:
        try:
            return max(0, int(getattr(self, 'capacity', 0)) - int(self.get_items_total_quantity()))
        except Exception:
            return 0

    def get_remaining_for_type(self, item_type: str):
        """返回指定类型的剩余可放置容量；如果未配置类型上限，返回None表示无限制（仅受总容量约束）。"""
        try:
            cap_type = None
            if self.capacity_by_type and item_type in self.capacity_by_type:
                cap_type = int(self.capacity_by_type[item_type])
            elif self.per_type_default is not None:
                cap_type = int(self.per_type_default)
            if cap_type is None:
                return None
            cur_type_q = self.get_item_quantity(item_type)
            return max(0, cap_type - int(cur_type_q))
        except Exception:
            return None

    def get_remaining_by_type(self, types: list[str]) -> dict:
        out = {}
        for t in types:
            rem = self.get_remaining_for_type(t)
            if rem is not None:
                # 仍需受总剩余约束
                out[t] = max(0, min(int(rem), int(self.get_remaining_total())))
        return out
    
    def remove_item(self, item_type, quantity=1):
        """从格子中移除物品"""
        print(f"DEBUG: 尝试移除物品，类型: {item_type}, 数量: {quantity}")
        
        for i, item in enumerate(self.items):
            if item.item_type == item_type:
                if item.quantity >= quantity:
                    item.quantity -= quantity
                    print(f"DEBUG: 成功 - 移除物品，剩余数量: {item.quantity}")
                    
                    if item.quantity == 0:
                        removed_item = self.items.pop(i)
                        print(f"DEBUG: 物品数量为0，完全移除: {removed_item}")
                    
                    return True
                else:
                    print(f"DEBUG: 失败 - 物品数量不足，现有: {item.quantity}, 请求: {quantity}")
                    return False
        
        print(f"DEBUG: 失败 - 未找到物品类型: {item_type}")
        return False
    
    def get_items_total_quantity(self):
        """获取物品总数量"""
        total = sum(item.quantity for item in self.items)
        print(f"DEBUG: 获取物品总数量: {total}")
        return total
    
    def get_item_quantity(self, item_type):
        """获取特定物品类型的数量"""
        for item in self.items:
            if item.item_type == item_type:
                print(f"DEBUG: 获取物品 {item_type} 数量: {item.quantity}")
                return item.quantity
        print(f"DEBUG: 物品 {item_type} 不存在，数量: 0")
        return 0
    
    def get_display_name(self):
        """获取地形的完整显示名称，包含地形和物品信息"""
        
        # Table特殊处理：始终显示T符号
        if self.terrain_type == 'table':
            result = 'T'
            # print(f"DEBUG: 获取显示名称(Table特殊处理): {result}")
            return result
        
        # 优先显示物品信息：如果有物品，显示物品类型的第一个字符
        if self.can_store_items and self.items:
            # 获取第一个物品的类型，取第一个字符，保持小写避免与墙体(W)冲突
            first_item_type = self.items[0].item_type
            # 资源显示映射：wood->w, sand->s, stone->s (小写，避免与W墙体冲突)
            display_mapping = {
                'wood': 'w',
                'sand': 's', 
                'stone': 'S'  # 石头也显示为s，通过mesh_type区分
            }
            display_char = display_mapping.get(first_item_type, first_item_type[0].lower() if first_item_type else self.display_symbol)
            result = display_char
            # print(f"DEBUG: 获取显示名称(优先物品): {result} (物品: {first_item_type})")
            return result
        
        # 没有物品时的显示：
        # - 对于资源占位地形(resource)，为空时应显示为空地('.') 以保持状态一致
        if self.terrain_type == 'resource':
            result = '.'
            return result
        # - 其他地形按其基础符号显示
        result = self.display_symbol
        # print(f"DEBUG: 获取显示名称(基础地形): {result}")
        return result
    
    def is_depleted(self):
        """重写耗尽检查，考虑物品存储"""
        if self.terrain_type.endswith('_source'):
            # 资源源类型的耗尽检查
            depleted = super().is_depleted()
            print(f"DEBUG: 资源源耗尽检查: {depleted}")
            return depleted
        else:
            # 存储类型的耗尽检查
            total_items = self.get_items_total_quantity()
            depleted = total_items >= self.capacity
            print(f"DEBUG: 存储地形耗尽检查，物品总数: {total_items}, 容量: {self.capacity}, 耗尽: {depleted}")
            return depleted
    
    def get_terrain_info(self):
        """获取地形的详细信息"""
        info = {
            'terrain_type': self.terrain_type,
            'position': self.pos,
            'traversable': self.traversable,
            'can_store_items': self.can_store_items,
            'capacity': self.capacity,
            'current_items': len(self.items),
            'total_quantity': self.get_items_total_quantity(),
            'items_detail': [{'type': item.item_type, 'quantity': item.quantity} for item in self.items],
            'display_name': self.get_display_name()
        }
        print(f"DEBUG: 获取地形信息: {info}")
        return info
    
    def __repr__(self):
        """重写对象表示"""
        items_info = f" items={self.items}" if self.items else ""
        return f"EnhancedCapacityMesh('{self.terrain_type}'@{self.pos}, capacity={self.capacity}{items_info})"


# 地形工厂函数
def create_terrain(terrain_type, position, **kwargs):
    """创建地形的工厂函数"""
    print(f"DEBUG: 创建地形，类型: {terrain_type}, 位置: {position}, 参数: {kwargs}")
    
    # 处理特殊形状
    shape = kwargs.get('shape')
    if shape is not None and not isinstance(shape, np.ndarray):
        shape = np.array(shape, dtype=str)
        kwargs['shape'] = shape
    
    terrain = EnhancedCapacityMesh(terrain_type, position, **kwargs)
    print(f"DEBUG: 地形创建成功: {terrain}")
    return terrain


# 测试代码
if __name__ == "__main__":
    print("=== 测试EnhancedCapacityMesh ===")
    
    # 测试空地
    ground = create_terrain('empty', (5, 5))
    print(f"空地创建: {ground}")
    
    # 测试添加物品
    ground.add_item('wood', 2)
    ground.add_item('stone', 1)
    print(f"添加物品后: {ground}")
    
    # 测试显示名称
    print(f"显示名称: {ground.get_display_name()}")
    
    # 测试山脉（不可通行）
    mountain = create_terrain('mountain', (3, 3))
    print(f"山脉创建: {mountain}")
    print(f"山脉可通行: {mountain.traversable}")
    
    # 测试巢穴
    nest = create_terrain('nest', (7, 7), capacity=3)
    print(f"巢穴创建: {nest}")
    nest.add_item('food', 2)
    print(f"巢穴添加食物后: {nest.get_display_name()}")
    
    print("=== 测试完成 ===")
