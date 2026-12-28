
import matplotlib.pyplot as plt

# Inspect the difficult metal nut examples
cases = [
    (
        "Normal metal nut",
        DATASET / "metal_nut/test/good/000.png"
    ),
    (
        "Metal nut scratch",
        DATASET / "metal_nut/test/scratch/000.png"
    )
]

fig, axes = plt.subplots(2, 3, figsize=(12, 8))

for row, (label, image_path) in enumerate(cases):

    image = Image.open(image_path).convert("RGB")
    result = predict_anomaly(image, "metal_nut")

    mask = np.array(result["segmentation_mask"])
    heatmap = np.array(result["heatmap"])

    axes[row, 0].imshow(image)
    axes[row, 0].set_title(f"{label}\nOriginal")

    axes[row, 1].imshow(heatmap, cmap="jet")
    axes[row, 1].set_title(
        f"PatchCore heatmap\n{result['prediction']}"
    )

    axes[row, 2].imshow(mask, cmap="gray", vmin=0, vmax=255)
    axes[row, 2].set_title("U-Net segmentation")

    for ax in axes[row]:
        ax.axis("off")

plt.tight_layout()

output_path = (
    PROJECT_ROOT / "backend/models/integrated_metal_nut_test.png"
)

plt.savefig(output_path, dpi=150)
plt.close()

print("\nVisualization saved:", output_path)
