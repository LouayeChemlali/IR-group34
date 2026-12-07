from retrieve import entity_id


def select_passages(candidates, seen_entities, size=3):
    selected = [candidates[0]]
    if size == 1:
        return selected
    covered = seen_entities | {entity_id(candidates[0]["id"])}
    for candidate in candidates[1:]:
        entity = entity_id(candidate["id"])
        if entity not in covered:
            selected.append(candidate)
            covered.add(entity)
        if len(selected) == size:
            return sorted(selected, key=lambda item: item['rank'])
    selected_ids = {item["id"] for item in selected}
    for candidate in candidates:
        if candidate["id"] not in selected_ids:
            selected.append(candidate)
            selected_ids.add(candidate["id"])
        if len(selected) == size:
            break
    return sorted(selected, key=lambda item: item['rank'])
