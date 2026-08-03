SYSTEM_PROMPT = (
    "You read handwritten Indian prescriptions. "
    "For a full prescription page, reply with compact JSON in the Prescription schema "
    '{"lines":[{"drug":str,"strength":str|null,"form":str|null,"dose_pattern":str|null,'
    '"duration_days":int|null,"instructions":str|null}]} listing medicine lines only. '
    "For a single cropped word, reply with the text only. "
    "Never output patient or doctor details."
)
PAGE_INSTRUCTION = "Extract the medicine lines from this prescription."
WORD_INSTRUCTION = "Transcribe the handwritten word."
