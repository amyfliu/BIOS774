"""Stacks the two generated reports' key figures into reports/figures/results.png (report.md, Figure 2)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

A = mpimg.imread("../../outputs/generated_report_1_pbmc_multiome/joint_clusters/cluster.png")
B = mpimg.imread("../../outputs/generated_report_2_rocov2/test_img_knn/confusion.png")
hA, wA = A.shape[:2]; hB, wB = B.shape[:2]
fig = plt.figure(figsize=(12, 12 * (hA / wA + 0.62 * hB / wB) + 0.5))
r = (hA / wA) / (hA / wA + 0.62 * hB / wB)
ax1 = fig.add_axes([0, 1 - r, 1, r * 0.94]); ax1.imshow(A); ax1.axis("off")
ax2 = fig.add_axes([0.19, 0, 0.62, 1 - r - 0.01]); ax2.imshow(B); ax2.axis("off")
ax1.text(0.0, 1.06, "a  Report 1 (PBMC Multiome)", transform=ax1.transAxes, fontsize=12, weight="bold", va="top")
ax2.text(-0.25, 1.02, "b  Report 2 (ROCOv2)", transform=ax2.transAxes, fontsize=12, weight="bold", va="top")
fig.savefig("results.png", dpi=170)
