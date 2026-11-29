"""Apply the recording's inspection policy to a visual result and selected OCR fields."""

if __package__:
    from .ocr_values import plausible_value
else:
    from ocr_values import plausible_value


def _selected(fields, name):
    field = fields.get(name, {})
    status = field.get("status", "missing")
    if status != "accepted":
        return None, status
    value = field.get("value")
    return (value, status) if plausible_value(name, value) else (None, "invalid")


def station_decision(prediction, ocr_enabled, inspection_year):
    """Keep visual status, completeness and the physical action independently observable."""
    visual = prediction["status"]
    messages = []
    if visual == "NOK":
        messages.append("Visual inspection NOK. Manual review required.")
    elif visual != "OK":
        messages.append(prediction.get("error") or "Visual inspection incomplete.")

    tare, tare_status = None, "not_checked"
    year, approval_status = None, "not_checked"
    valid = None
    if ocr_enabled:
        fields = prediction.get("ocr_fields", {})
        tare, tare_status = _selected(fields, "tare_kg")
        approval, approval_status = _selected(fields, "approval_until_date")
        if tare is None:
            messages.append("Tare could not be verified. Manual reading required.")
        if approval is None:
            messages.append("Certification date could not be verified. Manual reading required.")
        else:
            year = int(str(approval)[:4])
            if inspection_year is None:
                messages.append("Inspection year unknown. Approval validity could not be verified.")
            else:
                valid = year >= inspection_year
                if not valid:
                    messages.append(f"Certification expired. OCR read {year}.")

    complete = visual in ("OK", "NOK") and tare is not None and valid is not None
    if messages:
        action = "PUSH"
        final_status = "NOK" if visual == "NOK" or valid is False else "INCOMPLETE"
    elif complete:
        action, final_status = "FILL", "OK"
        messages.append("Visual and OCR checks passed.")
    else:
        action, final_status = None, "INCOMPLETE"
        messages.append("Visual OK. OCR disabled. Station clearance was not assessed.")
    return {"visual_status": visual, "final_status": final_status, "station_action": action,
            "inspection_complete": complete, "inspection_year": inspection_year,
            "tare_kg": tare, "tare_status": tare_status, "approval_until_year": year,
            "approval_status": approval_status, "approval_valid": valid, "decision_messages": messages}
