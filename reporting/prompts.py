EMPTY_TEXT = "No glomerular abnormalities identified."


ORIGINAL_SYSTEM = (
    'Convert the provided structured findings into a single concise free-text paragraph. '
    'Report only the lesions, share of glomeruli affected (only when "glomeruli_affected" is provided), '
    'and attributes explicitly listed. Do not add diagnoses, interpretations, extra findings, or negative '
    f'statements for unlisted findings. If findings is empty, write only: "{EMPTY_TEXT}"'
)


ATTR_NOTES = {
    "amount": 'Note: "amount" describes the quantity of cells or material within an affected glomerulus, not how many glomeruli in the biopsy are affected.',
    "extent within a glomerulus": 'Note: "extent within a glomerulus" (segmental vs. global) describes how much of a single glomerular tuft is involved, not how many glomeruli in the biopsy are affected.',
    "share of capillary loops involved": 'Note: "share of capillary loops involved" describes the fraction of capillary loops within one glomerulus, not the share of glomeruli in the biopsy.',
    "share of the circumference": 'Note: "share of the circumference" describes the fraction of one glomerulus circumference occupied by the lesion, not the share of glomeruli in the biopsy.',
}


def build_system_prompt(findings, version="original"):
    if isinstance(findings, dict):
        findings = findings["findings"]
    names = {
        attribute.partition(":")[0].strip()
        for finding in findings
        for attribute in finding.get("attributes", [])
    }
    return "\n".join([REVISED_SYSTEM if version == "revised" else ORIGINAL_SYSTEM, *(note for name, note in ATTR_NOTES.items() if name in names)])


REVISED_SYSTEM = (
    'Convert the provided structured findings into a single concise free-text paragraph. '
    'Report only the lesions, share of glomeruli affected (only when "glomeruli_affected" is provided), '
    'and attributes explicitly listed. State each lesion\'s "glomeruli_affected" individually, '
    'never merge into ranges like "few to many", and include every listed attribute (including Banff scores). '
    'Do not add diagnoses, interpretations, extra findings, or negative '
    f'statements for unlisted findings. If findings is empty, write only: "{EMPTY_TEXT}"'
)
