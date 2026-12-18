"""What doctors write. Every dose/duration entry must normalize to a value (tested)."""

DOSE_WRITTEN = ["1-0-1", "1-1-1", "1-0-0", "0-0-1", "0-1-0", "1-1-1-1", "BD", "OD", "TDS", "QID", "HS", "SOS"]
DURATION_WRITTEN = ["x 5d", "x 3d", "x 7d", "5/7", "3/7", "10/7", "2/52", "1/52", "1/12", "for 1 week", "for 2 weeks", "x 10 days"]
FORM_PREFIX = {"tablet": "Tab.", "capsule": "Cap.", "syrup": "Syp.", "injection": "Inj.", "drops": "Drops", "ointment": "Oint."}
INSTRUCTIONS = ["after food", "before food", "with water", "at bedtime", "if fever", "empty stomach"]

# Obviously fictional; never part of a label.
CLINICS = ["Sample Care Clinic", "Dr. Testwala's Clinic", "Placeholder Polyclinic", "Demo Health Centre", "Imaginary Family Clinic"]
PATIENTS = ["Rohit Testkumar", "Asha Samplesingh", "Mr. Demo Kumar", "Priya Fakename", "Ramesh Placeholder"]
