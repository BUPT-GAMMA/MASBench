"""
地形适配器 - 将EnhancedCapacityMesh集成到现有环境系统中
提供向后兼容的接口，确保现有代码正常运行
"""

import numpy as np
from masbench.enhanced_terrain import EnhancedCapacityMesh, create_terrain

class TerrainAdapter:
    """地形适配器，管理EnhancedCapacityMesh与现有系统的集成"""
    
    def __init__(self, env):
        """初始化适配器"""
        print(f"DEBUG: 初始化TerrainAdapter，环境: {env}")
        self.env = env
        self.enhanced_mesh_map = np.full_like(env.mesh_map, None, dtype=object)
        self._setup_terrain_mapping()
        print("DEBUG: TerrainAdapter初始化完成")
    
    def _setup_terrain_mapping(self):
        """设置地形符号到地形类型的映射 - 两层架构"""
        print("DEBUG: 设置地形符号映射（两层架构）")
        self.symbol_to_terrain = {
            '.': 'empty',       # 空地 - 地形层
            'M': 'mountain',    # 山 - 地形层
            'R': 'river',       # 河 - 地形层
            'W': 'wall',        # 墙 - 地形层
            'T': 'table',       # 工作台 - 地形层
            'F': 'forest',      # 森林 - 地形层
            'G': 'grass',       # 草地 - 地形层
            'r': 'resource',    # 资源地形 - 地形层，可放置物品层
            # 移除旧的物品特定符号，统一使用resource地形+物品的两层架构
        }
        print(f"DEBUG: 符号映射（两层架构）: {self.symbol_to_terrain}")
    
    def convert_existing_meshes(self):
        """将现有的CapacityMesh转换为EnhancedCapacityMesh，并为所有位置创建永久地形"""
        print("DEBUG: [TERRAIN_ADAPTER] 开始转换现有的mesh到EnhancedCapacityMesh，并创建完整地形图")
        
        converted_count = 0
        created_count = 0
        
        for i in range(self.env.mesh_map.shape[0]):
            for j in range(self.env.mesh_map.shape[1]):
                mesh = self.env.mesh_map[i, j]
                
                if mesh is not None and isinstance(mesh, EnhancedCapacityMesh):
                    # 已经是EnhancedCapacityMesh，直接复制引用，并确保在meshes列表中
                    print(f"DEBUG: [TERRAIN_ADAPTER] 位置({i}, {j}): 已经是EnhancedCapacityMesh，mesh={mesh}")
                    if hasattr(mesh, 'node'):
                        print(f"DEBUG: [TERRAIN_ADAPTER] 位置({i}, {j}): EnhancedCapacityMesh.node={mesh.node}")
                    else:
                        print(f"DEBUG: [TERRAIN_ADAPTER] ❌ 位置({i}, {j}): EnhancedCapacityMesh没有node属性!")
                    self.enhanced_mesh_map[i, j] = mesh
                    # 🎯 修复: 确保已经在meshes列表中
                    if mesh not in self.env.meshes:
                        self.env.meshes.append(mesh)
                        print(f"DEBUG: [TERRAIN_ADAPTER] 位置({i}, {j}): 已添加到meshes列表")
                    converted_count += 1
                elif mesh is not None:
                    # 需要转换的mesh
                    print(f"DEBUG: [TERRAIN_ADAPTER] 位置({i}, {j}): 转换mesh，原mesh={mesh}, type={type(mesh).__name__}")
                    if hasattr(mesh, 'node'):
                        print(f"DEBUG: [TERRAIN_ADAPTER] 位置({i}, {j}): 原mesh.node={mesh.node}")
                    terrain_type = self._infer_terrain_type(mesh)
                    if terrain_type:
                        enhanced_mesh = self._convert_mesh_to_enhanced(mesh, terrain_type)
                        print(f"DEBUG: [TERRAIN_ADAPTER] 位置({i}, {j}): 转换后enhanced_mesh={enhanced_mesh}")
                        if hasattr(enhanced_mesh, 'node'):
                            print(f"DEBUG: [TERRAIN_ADAPTER] 位置({i}, {j}): 转换后enhanced_mesh.node={enhanced_mesh.node}")
                        self.enhanced_mesh_map[i, j] = enhanced_mesh
                        # 更新原始mesh_map引用，并添加到meshes列表
                        self.env.mesh_map[i, j] = enhanced_mesh
                        self.env.meshes.append(enhanced_mesh)  # 🎯 修复: 添加到meshes列表以便渲染
                        print(f"DEBUG: [TERRAIN_ADAPTER] 位置({i}, {j}): 已更新原始mesh_map引用并添加到meshes列表")
                        converted_count += 1
                else:
                    # 为空位置创建永久地形，首先检查mesh_map中是否有mesh对象
                    mesh_in_map = self.env.mesh_map[i, j]
                    if mesh_in_map is not None:
                        # 如果mesh_map中有mesh对象，使用mesh的类型信息
                        print(f"DEBUG: [TERRAIN_ADAPTER] 位置({i}, {j}): mesh_map中有mesh对象: {mesh_in_map}, type={type(mesh_in_map).__name__}")
                        if hasattr(mesh_in_map, 'name'):
                            terrain_type = self.symbol_to_terrain.get(mesh_in_map.name, 'empty')
                            print(f"DEBUG: [TERRAIN_ADAPTER] 位置({i}, {j}): 根据mesh名称推断地形类型: {terrain_type}")
                        else:
                            terrain_type = 'empty'
                            print(f"DEBUG: [TERRAIN_ADAPTER] 位置({i}, {j}): mesh没有name属性，使用默认empty")
                    else:
                        # 如果没有mesh对象，才使用网格符号推断
                        grid_symbol = self.env.grid[i, j]
                        terrain_type = self.symbol_to_terrain.get(grid_symbol, 'empty')
                        print(f"DEBUG: [TERRAIN_ADAPTER] 位置({i}, {j}): mesh_map为空，根据网格符号推断: '{grid_symbol}' -> {terrain_type}")
                    
                    # 创建永久地形对象
                    print(f"DEBUG: [TERRAIN_ADAPTER] 位置({i}, {j}): 创建新永久地形，最终地形类型={terrain_type}")
                    permanent_terrain = create_terrain(terrain_type, (i, j))
                    print(f"DEBUG: [TERRAIN_ADAPTER] 位置({i}, {j}): 创建的永久地形={permanent_terrain}")
                    if hasattr(permanent_terrain, 'node'):
                        print(f"DEBUG: [TERRAIN_ADAPTER] 位置({i}, {j}): 新创建地形.node={permanent_terrain.node}")
                    else:
                        print(f"DEBUG: [TERRAIN_ADAPTER] ❌ 位置({i}, {j}): 新创建地形没有node属性!")
                    # 同时更新enhanced_mesh_map和原始mesh_map，并添加到meshes列表
                    self.enhanced_mesh_map[i, j] = permanent_terrain
                    self.env.mesh_map[i, j] = permanent_terrain
                    self.env.meshes.append(permanent_terrain)  # 🎯 修复: 添加到meshes列表以便渲染
                    created_count += 1
        
        print(f"DEBUG: [TERRAIN_ADAPTER] 地形转换完成，共转换 {converted_count} 个mesh，创建 {created_count} 个新地形")
        
        # 确保所有新创建的EnhancedCapacityMesh对象都有正确的node属性
        print("DEBUG: [TERRAIN_ADAPTER] 开始确保所有EnhancedCapacityMesh对象都有正确的node属性")
        from masbench.physics import Node
        for i in range(self.enhanced_mesh_map.shape[0]):
            for j in range(self.enhanced_mesh_map.shape[1]):
                mesh = self.enhanced_mesh_map[i, j]
                if mesh is not None and isinstance(mesh, EnhancedCapacityMesh):
                    if mesh.node is None:
                        print(f"DEBUG: [TERRAIN_ADAPTER] 修复位置({i}, {j})的mesh.node为None问题")
                        mesh.node = Node(mesh)
                        print(f"DEBUG: [TERRAIN_ADAPTER] 位置({i}, {j}) mesh.node已创建: {mesh.node}")
        print("DEBUG: [TERRAIN_ADAPTER] 所有EnhancedCapacityMesh对象的node属性修复完成")
    
    def _infer_terrain_type(self, mesh):
        """推断mesh的地形类型"""
        print(f"DEBUG: 推断mesh地形类型，mesh名称: {mesh.name}")
        
        if hasattr(mesh, 'name') and mesh.name in self.symbol_to_terrain:
            terrain_type = self.symbol_to_terrain[mesh.name]
            print(f"DEBUG: 根据名称推断地形类型: {terrain_type}")
            return terrain_type
        
        # 根据其他属性推断
        if hasattr(mesh, 'static') and mesh.static:
            if hasattr(mesh, 'capacity') and mesh.capacity > 0:
                print("DEBUG: 推断为资源源类型")
                return 'resource_source'
            else:
                print("DEBUG: 推断为静态障碍物")
                return 'wall'
        
        print("DEBUG: 无法推断地形类型，使用默认empty")
        return 'empty'
    
    def _convert_mesh_to_enhanced(self, mesh, terrain_type):
        """将普通mesh转换为EnhancedCapacityMesh"""
        print(f"DEBUG: 转换mesh到EnhancedCapacityMesh，类型: {terrain_type}")
        
        # 获取配置参数
        config = EnhancedCapacityMesh.TERRAIN_CONFIG.get(terrain_type, 
                                                        EnhancedCapacityMesh.TERRAIN_CONFIG['empty'])
        
        # 创建增强mesh
        enhanced_mesh = EnhancedCapacityMesh(
            terrain_type=terrain_type,
            position=mesh.pos,
            shape=mesh.shape,
            capacity=getattr(mesh, 'capacity', config[3]),
            name=mesh.name
        )
        
        # 复制其他属性
        enhanced_mesh.static = mesh.static
        enhanced_mesh.mass = mesh.mass
        
        print(f"DEBUG: mesh转换完成: {enhanced_mesh}")
        return enhanced_mesh
    
    def create_terrain(self, terrain_type, position, **kwargs):
        """创建新地形并添加到环境中"""
        print(f"DEBUG: 创建新地形，类型: {terrain_type}, 位置: {position}")
        
        terrain = create_terrain(terrain_type, position, **kwargs)
        
        # 放置到环境中
        terrain.place(self.env.grid, self.env.mesh_map)
        self.env.meshes.append(terrain)
        
        # 更新增强mesh映射
        y, x = position
        if 0 <= y < self.enhanced_mesh_map.shape[0] and 0 <= x < self.enhanced_mesh_map.shape[1]:
            self.enhanced_mesh_map[y, x] = terrain
        
        print(f"DEBUG: 地形创建并放置完成: {terrain}")
        return terrain
    
    def get_terrain_at(self, position):
        """获取指定位置的增强地形"""
        y, x = position
        if 0 <= y < self.enhanced_mesh_map.shape[0] and 0 <= x < self.enhanced_mesh_map.shape[1]:
            terrain = self.enhanced_mesh_map[y, x]
            print(f"DEBUG: 获取位置 {position} 的永久地形: {terrain}")
            return terrain
        print(f"DEBUG: 位置 {position} 超出范围")
        return None
    
    def is_traversable(self, position):
        """检查位置是否可通行"""
        terrain = self.get_terrain_at(position)
        if terrain:
            traversable = terrain.traversable
            print(f"DEBUG: 位置 {position} 地形类型: {getattr(terrain, 'terrain_type', 'unknown')}, 可通行性: {traversable}")
            return traversable
        
        # 默认行为：检查网格字符
        y, x = position
        if 0 <= y < self.env.grid.shape[0] and 0 <= x < self.env.grid.shape[1]:
            cell = self.env.grid[y, x]
            traversable = cell == '.'  # 只有空地可通行
            print(f"DEBUG: 根据网格字符检查通行性，字符: '{cell}', 可通行: {traversable}")
            return traversable
        
        print(f"DEBUG: 位置 {position} 无效，不可通行")
        return False
    
    def add_item_to_terrain(self, position, item_type, quantity=1):
        """向指定位置的地形添加物品"""
        print(f"DEBUG: 尝试向位置 {position} 添加物品: {item_type} x{quantity}")
        
        terrain = self.get_terrain_at(position)
        if terrain and hasattr(terrain, 'add_item'):
            success = terrain.add_item(item_type, quantity)
            print(f"DEBUG: 添加物品结果: {success}")
            return success
        
        print("DEBUG: 无法添加物品 - 地形不支持或不存在")
        return False
    
    def remove_item_from_terrain(self, position, item_type, quantity=1):
        """从指定位置的地形移除物品"""
        print(f"DEBUG: 尝试从位置 {position} 移除物品: {item_type} x{quantity}")
        
        terrain = self.get_terrain_at(position)
        if terrain and hasattr(terrain, 'remove_item'):
            success = terrain.remove_item(item_type, quantity)
            print(f"DEBUG: 移除物品结果: {success}")
            return success
        
        print("DEBUG: 无法移除物品 - 地形不支持或不存在")
        return False
    
    def get_terrain_info(self, position):
        """获取地形的详细信息"""
        print(f"DEBUG: 获取位置 {position} 的地形信息")
        
        terrain = self.get_terrain_at(position)
        if terrain and hasattr(terrain, 'get_terrain_info'):
            info = terrain.get_terrain_info()
            print(f"DEBUG: 地形信息: {info}")
            return info
        
        # 返回基础信息
        y, x = position
        if 0 <= y < self.env.grid.shape[0] and 0 <= x < self.env.grid.shape[1]:
            info = {
                'terrain_type': 'unknown',
                'position': position,
                'grid_symbol': self.env.grid[y, x],
                'has_mesh': self.env.mesh_map[y, x] is not None,
                'traversable': self.env.grid[y, x] == '.',
                'can_store_items': False
            }
            print(f"DEBUG: 基础地形信息: {info}")
            return info
        
        print("DEBUG: 无法获取地形信息 - 位置无效")
        return None


def integrate_terrain_system(env):
    """集成地形系统到环境中的便捷函数"""
    print("DEBUG: 开始集成地形系统到环境")
    
    # 创建适配器
    adapter = TerrainAdapter(env)
    
    # 转换现有mesh
    adapter.convert_existing_meshes()
    
    # 将适配器附加到环境
    env.terrain_adapter = adapter
    
    print("DEBUG: 地形系统集成完成")
    return adapter


# 测试代码
if __name__ == "__main__":
    print("=== 测试TerrainAdapter ===")
    
    # 模拟环境对象（简化测试）
    class MockEnv:
        def __init__(self):
            self.grid = np.full((10, 10), '.', dtype=str)
            self.mesh_map = np.full_like(self.grid, None, dtype=object)
            self.meshes = []
    
    mock_env = MockEnv()
    
    # 创建适配器
    adapter = TerrainAdapter(mock_env)
    
    # 测试创建地形
    ground = adapter.create_terrain('empty', (5, 5))
    mountain = adapter.create_terrain('mountain', (3, 3))
    
    # 测试通行性检查
    print(f"地面可通行: {adapter.is_traversable((5, 5))}")
    print(f"山脉可通行: {adapter.is_traversable((3, 3))}")
    
    # 测试物品操作
    ground.add_item('wood', 2)
    print(f"地面信息: {adapter.get_terrain_info((5, 5))}")
    
    print("=== 测试完成 ===")