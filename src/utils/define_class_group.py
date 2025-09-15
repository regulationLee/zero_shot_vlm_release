from typing import Dict, List, Tuple, Any, Iterable, Union


# Groups for RELAXED evaluation (names must match your pos_*.pt 'class' fields)
CLASS_GROUPS_RAW: Dict[str, List[str]] = {
    "building":   ["house", "factory", "shed"],
    "vegetation": ["single_tree", "group_of_trees"],
    "burial":     ["Mound_with_Headstone", "Headstone_without_Mound"],
    "polytunnel": ["polytunnel_with_cover", "polytunnel_no_cover"],
    "field":      ["with_crop", "without_crop"],
}

CLASS_GROUPS_ID: Dict[str, int] = {
    "burial": 0,
    "vegetation": 1,
    "polytunnel": 2,
    "building": 3,
    "field": 4,
}