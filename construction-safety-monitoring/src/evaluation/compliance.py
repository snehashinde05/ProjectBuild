from __future__ import annotations
from typing import List, Dict, Tuple
from src.core.utils import Det, center_of_bbox, point_in_bbox

def assign_ppe_to_persons(persons: List[Det], ppe: List[Det]) -> Dict[int, List[Det]]:
    """
    Assign each PPE det to a person if PPE center lies inside person bbox.
    Returns: person_index -> list of ppe dets
    """
    mapping: Dict[int, List[Det]] = {i: [] for i in range(len(persons))}
    for d in ppe:
        c = center_of_bbox(d.bbox)
        for i, p in enumerate(persons):
            if point_in_bbox(c, p.bbox):
                mapping[i].append(d)
                break
    return mapping

def compliance_from_dets(
    dets: List[Det],
    person_cls: int,
    helmet_ok_cls: int,
    vest_ok_cls: int,
    conf_min: float = 0.25
) -> Dict[str, float | int]:
    persons = [d for d in dets if d.cls == person_cls and d.conf >= conf_min]
    helmet = [d for d in dets if d.cls == helmet_ok_cls and d.conf >= conf_min]
    vest = [d for d in dets if d.cls == vest_ok_cls and d.conf >= conf_min]

    mapping = assign_ppe_to_persons(persons, helmet + vest)

    compliant = 0
    for i in range(len(persons)):
        has_helmet = any(x.cls == helmet_ok_cls for x in mapping[i])
        has_vest = any(x.cls == vest_ok_cls for x in mapping[i])
        if has_helmet and has_vest:
            compliant += 1

    total = len(persons)
    rate = compliant / (total + 1e-6)

    return {"total_workers": total, "compliant_workers": compliant, "compliance_rate": rate}
