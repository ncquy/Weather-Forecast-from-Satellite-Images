# Data setup

The competition data are not stored in Git. Download them from the competition's supplied FAU SharePoint links:

- [Training and validation images archive (`images.zip`, about 1.4 GB)](https://fau-my.sharepoint.com/:u:/g/personal/vadzic_fau_edu1/IQC50mgRGJxATr51FZWx5MijAdg8hQyJzaMrjnJSF_kHwNA?e=ar96U3)
- [Test images](https://fau-my.sharepoint.com/:u:/g/personal/vadzic_fau_edu1/IQDY42aeh8wKTKbXUMeIT5EVAXPd27J7ixJ_r52h13hgwH0?e=ybjJxg)

The training code expects this local layout:

```text
data/
├── train.csv
├── test.csv
└── images/
    ├── training/
    ├── validation/
    └── test/
```

`train.csv` contains 40,000 labeled training images and the columns `rain`, `rainfall_rate_mm_h`, `rain_coverage_pct`, and `rain_amount` in addition to the image name and sequence index. `test.csv` is the 10,993-row submission template. Its `Image` order must be preserved; the prediction column is named `Rain_amount`.

The image archives and CSVs are distributed separately from this repository. The root `.gitignore` excludes the local `data/` directory.
