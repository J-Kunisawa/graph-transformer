import enum


class NodeType(enum.IntEnum):
    """メッシュノードの種別。モデル入力のワンホット化や、境界条件・損失の対象選択に使う。"""
    
    # 通常流体のノード。
    NORMAL = 0
    
    # 障害物の表面。
    OBSTACLE = 1
    
    # 翼の表面。
    AIRFOIL = 2
    
    # 変位や荷重を指定する制御点。
    HANDLE = 3
    
    # 流入境界。
    INFLOW = 4
    
    # 流出境界。
    OUTFLOW = 5
    
    # 壁面境界。
    WALL_BOUNDARY = 6
    
    # ノード種別のワンホット表現の次元数。
    SIZE = 9


# 大域アテンションの基準にするノード種別。
GLOBAL_ATTENTION_NODE = NodeType.WALL_BOUNDARY
