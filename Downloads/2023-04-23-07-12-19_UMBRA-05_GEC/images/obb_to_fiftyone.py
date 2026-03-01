import fiftyone as fo
import os
from PIL import Image

# ==============================
# CONFIG
# ==============================
DATASET_NAME = "sar_ships_all"

DATASET_FOLDERS = [
    r"C:\Users\Raghu\Downloads\2023-04-23-07-12-19_UMBRA-05_GEC\images\2023-03-25-02-22-27_UMBRA-04_GEC",
    r"C:\Users\Raghu\Downloads\2023-04-23-07-12-19_UMBRA-05_GEC\images\2023-04-23-07-12-19_UMBRA-05_GEC",
    r"C:\Users\Raghu\Downloads\2023-04-23-07-12-19_UMBRA-05_GEC\images\2023-01-27-13-02-56_UMBRA-04_GEC",
]

OUTPUT_CONVERTED_DIR = "converted_images"  # where PNGs go

# ==============================
# Reset dataset
# ==============================
if DATASET_NAME in fo.list_datasets():
    fo.delete_dataset(DATASET_NAME)

dataset = fo.Dataset(DATASET_NAME)

# Create converted folder if needed
os.makedirs(OUTPUT_CONVERTED_DIR, exist_ok=True)

# ==============================
# Helper: Convert TIF → PNG
# ==============================
def convert_if_needed(img_path):
    ext = os.path.splitext(img_path)[1].lower()

    # If already PNG/JPG, return as-is
    if ext in [".png", ".jpg", ".jpeg"]:
        return img_path

    # Convert TIF → PNG
    if ext in [".tif", ".tiff"]:
        img = Image.open(img_path)

        new_name = os.path.splitext(os.path.basename(img_path))[0] + ".png"
        new_path = os.path.join(OUTPUT_CONVERTED_DIR, new_name)

        # Convert only once
        if not os.path.exists(new_path):
            print(f"Converting {img_path} → {new_path}")
            img.save(new_path, "PNG")

        return new_path

    return img_path


# ==============================
# Load each dataset
# ==============================
for folder in DATASET_FOLDERS:
    print(f"\nLoading dataset: {folder}")

    image_dir = os.path.join(folder, "images")
    label_dir = os.path.join(folder, "labels")

    for img_name in os.listdir(image_dir):
        if not img_name.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
            continue

        original_img_path = os.path.join(image_dir, img_name)

        # 🔥 Convert if needed
        img_path = convert_if_needed(original_img_path)

        # Label mapping (uses original basename)
        base_name = os.path.splitext(img_name)[0]
        label_path = os.path.join(label_dir, base_name + ".txt")

        sample = fo.Sample(filepath=img_path)
        polygons = []

        # Load YOLO OBB corner labels
        if os.path.exists(label_path):
            with open(label_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 9:
                        continue

                    coords = list(map(float, parts[1:]))

                    poly = fo.Polyline(
                        label="Ship",
                        points=[[
                            [coords[0], coords[1]],
                            [coords[2], coords[3]],
                            [coords[4], coords[5]],
                            [coords[6], coords[7]],
                        ]],
                        closed=True,
                    )
                    polygons.append(poly)

        sample["rotated_boxes"] = fo.Polylines(polylines=polygons)

        # Optional: track dataset origin
        sample["source_dataset"] = os.path.basename(folder)

        dataset.add_sample(sample)

print("\n✅ Total samples loaded:", len(dataset))

# ==============================
# Launch FiftyOne
# ==============================
session = fo.launch_app(dataset)
session.wait()