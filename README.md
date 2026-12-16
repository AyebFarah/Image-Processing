# Image Processing Labs

Three hands-on labs in Python, from loading an image to measuring how well a segmentation matches a ground-truth mask. The notebooks are written in French. Figures below are taken from their saved outputs.

| Notebook | Lab | What it covers |
|---|---|---|
| [01 — Basics](notebooks/01_Image_Processing_Basics.ipynb) | TP1 | Load, display, save, grayscale, resize, crop, rotate, translate, color channels |
| [02 — Histogram equalization](notebooks/02_Histogram_Equalization_and_Contrast_Enhancement.ipynb) | TP2 | Global HE, AHE, CLAHE, and a reproduction of four methods on retinal images |
| [03 — Segmentation](notebooks/03_Image_Segmentation_and_Evaluation.ipynb) | TP3 | Edges, thresholding, k-means, region growing, then Jaccard and Dice on a labeled set |

## TP1 — OpenCV basics

OpenCV reads color images as **BGR**. Matplotlib displays arrays as **RGB**, so a raw `cv2.imread` result looks wrong until the channels are swapped.

| Shown straight from OpenCV | After BGR → RGB |
|---|---|
| ![Cat displayed with swapped channels](docs/figures/01-cat-bgr.png) | ![Cat displayed in the correct order](docs/figures/01-cat-rgb.png) |

The rest of the lab treats an image as an array you can slice and transform:

- Convert to grayscale (`N×M` instead of `N×M×3`), resize, crop, rotate, and translate.
- Split the red, green, and blue channels. On the flower, the petals live in the red channel and the center in the green channel.
- Build a binary mask of the dominant channel at each pixel. The flower is almost entirely red-dominant. Blue almost never wins.
- Build an image from a NumPy array and write it to disk.

![Red, green, and blue channels of the flower](docs/figures/01-channels.png)

![Pixels where red, green, or blue is the strongest channel](docs/figures/01-color-dominance.png)

![Original flower and the same image rotated by 45 degrees](docs/figures/01-rotation.png)

## TP2 — Histogram equalization

`vallee.png` is low contrast: most pixels sit in a narrow band of mid-to-light gray, and the cumulative distribution rises steeply. Global histogram equalization (`cv.equalizeHist`) spreads those intensities across the full range and makes the CDF much closer to a straight line.

![Valley before and after global histogram equalization](docs/figures/02-he-1.png)

![Histogram and CDF before and after equalization](docs/figures/02-he-2.png)

Adaptive methods work locally instead of on the whole image:

- **AHE** (scikit-image, disk of radius 30) lifts detail in both dark and bright regions. It also amplifies noise in flat areas.
- **CLAHE** adds a clip limit so that local contrast cannot run away. A low `clipLimit` (around 1) keeps a natural look. Values of 4–8 pull out more detail and start to look harsh. Smaller tiles equalize more locally. Larger tiles behave more like a global stretch.

![CLAHE on the valley for several clip limits and tile sizes](docs/figures/02-clahe.png)

### Retinal images

The same idea is applied to four fundus photographs, following Salem et al. (2019). Two of the methods are implemented from scratch:

| Method | Idea |
|---|---|
| **HE** | Global histogram equalization |
| **CHE** | Map intensities through the cumulative distribution (equation 7 of the paper) |
| **QDHE** | Split the histogram into four quartile ranges, clip each one, then equalize them separately |
| **CLAHE** | Local equalization with a clip limit |

![Original retina and the four equalization methods](docs/figures/02-retina-methods.png)

HE and CHE are the same transform here, and both rewrite the image: MSE stays around 2300–2700 and PSNR stays near 14 dB. QDHE keeps brightness by working inside each quartile, so the error drops sharply (MSE 23–202, PSNR 25–34 dB). CLAHE is the method the lab keeps for retina: contrast goes up, noise stays limited, and the standard deviation stays close to the original image. That matches the paper, which recommends CLAHE for retina and QDHE for other medical images.

![MSE, PSNR, and standard deviation for HE, CHE, QDHE, and CLAHE on four retina images](docs/figures/02-metrics.png)

| Image | Method | MSE | PSNR (dB) | SD |
|---|---|---:|---:|---:|
| Retina 1 | HE / CHE | 2738.11 | 13.76 | 83.55 |
| Retina 1 | QDHE | 23.35 | 34.45 | 73.85 |
| Retina 1 | CLAHE | 228.71 | 24.54 | 70.64 |
| Retina 2 | HE / CHE | 2682.32 | 13.85 | 83.70 |
| Retina 2 | QDHE | 201.99 | 25.08 | 54.35 |
| Retina 2 | CLAHE | 139.89 | 26.67 | 50.43 |
| Retina 3 | HE / CHE | 2268.62 | 14.57 | 84.25 |
| Retina 3 | QDHE | 86.19 | 28.78 | 57.97 |
| Retina 3 | CLAHE | 123.27 | 27.22 | 56.81 |
| Retina 4 | HE / CHE | 2685.45 | 13.84 | 83.89 |
| Retina 4 | QDHE | 92.31 | 28.48 | 51.43 |
| Retina 4 | CLAHE | 110.68 | 27.69 | 49.67 |

Original standard deviations: 75.56, 47.29, 55.59, 47.44.

## TP3 — Segmentation and evaluation

### Methods on three test images

![Leaf, tools, and mandrill used as test images](docs/figures/03-test-images.png)

**Edges.** A Gaussian blur, then Sobel. Horizontal and vertical gradients, magnitude, and gradient orientation are all shown. Thresholding the magnitude is brittle: a low threshold (20–30) keeps a lot of noise, 40–60 keeps the main contours, and 80 and above starts deleting real edges. Otsu on the gradient magnitude does not fix this, because it ignores the shape of the contour. Canny (smoothing, non-maximum suppression, hysteresis) produces thinner, cleaner edges. On this image Sobel at threshold 20 marks 5087 edge pixels; Canny marks fewer. A probabilistic Hough transform on those Canny edges finds the long straight body of the screw: 3 lines at threshold 50, 2 at 100, and none at 150.

![Sobel gradients on the tools image](docs/figures/03-sobel.png)

![Canny edges and the lines kept by the Hough transform](docs/figures/03-hough.png)

**Thresholding.** The leaf histogram is bimodal (background near intensity 82, leaf near 195). The hand-picked threshold is the midpoint, **T = 139**. Otsu, which maximizes between-class variance, chooses **T = 129**. The two masks are close. Otsu labels a slightly larger leaf: 22.35% of the pixels, against 19.66% for the manual cut.

![Manual threshold at 139 compared with Otsu at 129](docs/figures/03-otsu.png)

**K-means** clusters pixel intensities and ignores position. With k = 2 the tools separate from the background. k = 3 and k = 4 pick up shading on the metal. From k = 5 upward the background breaks into noise.

![K-means on the tools image for k from 2 to 8](docs/figures/03-kmeans.png)

**Region growing** is written from scratch: an 8-connected flood fill, a queue, and a running mean of the region. A pixel joins while it stays within a threshold of that mean. With no click, the seed falls at the center of the mandrill `(256, 256)`. The threshold used for “0.1” on an 8-bit image is 25 gray levels. A small threshold stays on the nose. A large one spills into the muzzle and the fur.

![Region grown from the center of the mandrill and drawn back on the image](docs/figures/03-region-growing.png)

### Labeled dataset

Four categories, each image paired with a ground-truth mask: `1objet`, `2objets`, `Embryons`, and `textfort`. Sample pairs from the notebooks:

**One object.** A single foreground region on a simpler background.

![Three images from the one-object set and their masks](docs/figures/03-dataset-1objet.png)

**Two objects.** Two separate foreground regions.

![Three images from the two-object set and their masks](docs/figures/03-dataset-2objets.png)

**Embryos.** Low contrast, and the reference masks mark more than one region inside the cell.

![Three embryo images and their reference labels](docs/figures/03-dataset-embryons.png)

**Strong texture.** Foreground and background share a lot of fine detail, so a raw threshold is less stable.

![Three textured images and their masks](docs/figures/03-dataset-textfort.png)

Each image is preprocessed in four ways (none, Gaussian 5×5, median 5×5, CLAHE), then segmented with Otsu and with region growing. Masks are scored with the Jaccard index and the Dice coefficient.

### Scores

Mean over the whole dataset:

| Method | Preprocessing | Jaccard | Dice |
|---|---|---:|---:|
| Otsu | Median | **0.671** | **0.753** |
| Otsu | Gaussian | 0.668 | 0.751 |
| Otsu | None | 0.643 | 0.730 |
| Otsu | CLAHE | 0.528 | 0.644 |
| Region growing | Median | 0.302 | 0.386 |
| Region growing | Gaussian | 0.286 | 0.367 |
| Region growing | None | 0.260 | 0.337 |
| Region growing | CLAHE | 0.105 | 0.145 |

Best Otsu result inside each category:

| Dataset | Preprocessing | Jaccard | Dice |
|---|---|---:|---:|
| 2objets | None | 0.892 | 0.927 |
| 1objet | Gaussian | 0.819 | 0.896 |
| textfort | Median | 0.792 | 0.867 |
| Embryons | Median | 0.202 | 0.336 |

What the numbers say:

- Otsu is ahead of region growing on every category. Region growing hangs on the seed and on the similarity threshold, so the same settings do not travel well across images.
- A median or Gaussian filter is the useful preprocessing. It removes noise without moving the object boundary much. On `2objets` the images are already easy, and skipping the filter is slightly better (Dice 0.927).
- CLAHE, which helped the retina images, lowers the segmentation scores here. It boosts noise as well as contrast, and both Otsu and region growing pick that noise up. The drop is largest on `textfort` and on region growing.
- `Embryons` stays near a Dice of 0.33 no matter the filter. The cells are low contrast and the reference labels are more complex than a single bright blob on a dark background.

## Layout

```
notebooks/     the three labs
docs/figures/  figures exported from the notebook outputs
requirements.txt
```

## Run

```bash
pip install -r requirements.txt
```

Open the notebooks from `notebooks/`. Test images used by TP1 and TP2 (`Cat.jpg`, `fleur.png`, `vallee.png`, `feuille.png`, `outil.png`, `mandrillgray.jpg`, and the four `*_left.jpg` retina files) are expected next to the notebook that loads them. They are not stored in this repository.

TP3 reads the labeled set from Google Drive:

```python
BASE_PATH = "/content/drive/MyDrive/Traitement d'image/Datasets"
```

Point `BASE_PATH` at a local `images/` and `verite_terrain/` tree if you run that notebook outside Colab, and drop the `google.colab` import. Ground-truth names follow `{name}v.png` (or `.jpg` / `.bmp`), except embryos, which use `label{number}.bmp`.

## Stack

Python, OpenCV, NumPy, pandas, SciPy, scikit-image, scikit-learn, Matplotlib, Pillow. TP3 was run in Google Colab.

## Author

Farah Ayeb — Networks and Telecommunications Engineering, INSAT.
