
from src.data.history import (
    initialize_database,
    save_inspection,
    get_inspection_history
)

initialize_database()

record_id = save_inspection(
    filename="broken_large_test.png",
    category="bottle",
    unet_defect_area=0.0642,
    patchcore_anomaly_score=1.0,
    patchcore_defect_area=0.1847
)

print("Saved inspection ID:", record_id)

history = get_inspection_history()

print("\nInspection history:")

for record in history:
    print(record)
