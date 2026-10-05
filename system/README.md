# system — how the whole project fits together

Two tracks meet at one point. **Track A** trains 3D-DGGAN generators on
TotalSegmentator CT. **Track B** is Q\*, a calibrated voxel-wise quality map,
validated against a controlled corruption with exact ground truth. Track A
enters Track B only through **Q\*-G**, which applies Q\* to real generator
output.

```mermaid
flowchart TB
    subgraph DATA["data/"]
        TS["TotalSegmentator v2.0.1<br/>1228 CT scans, 1.5 mm, expert masks"]
        TS -->|"preprocess_v2.py<br/>cube in mm, fixed HU window, 128³"| CUBES["training cubes<br/>liver 783/83, spine 1019/117, brain 105/11"]
        TS -->|"extract_native_crops.py<br/>organ box + 12 mm, native spacing"| NATIVE["native crops with masks<br/>30 per organ"]
    end
    subgraph A["Track A - generators (training/, model/)"]
        CUBES --> TRAIN["train.py<br/>WGAN-GP, 3 critics, α = 3, EMA"]
        TRAIN --> W["weights/<br/>best held-out checkpoint"]
        W --> EVAL["evaluation/evaluate.py<br/>held-out SSIM, MAE, PSNR vs baselines"]
    end
    subgraph B["Track B - Q* (qstar/)"]
        NATIVE --> STUDY["study_native.py<br/>calibration, detection,<br/>misalignment, geometry"]
        STUDY --> SUM["summarize_native.py<br/>CIs over subjects"]
    end
    W --> QG["study_generator.py<br/>Q*-G on unseen patients"]
    CUBES --> QG
    SUM --> PAPER["paper/revision<br/>make_tables.py → LaTeX"]
    QG --> PAPER
    EVAL --> PAPER
    SUM --> GRAPHS["graphs/"]
    QG --> GRAPHS
    EVAL --> GRAPHS
```

| document | what it covers |
|---|---|
| [pipeline.md](pipeline.md) | the Q\* computation step by step, with the constants actually used |
| [data_flow.md](data_flow.md) | every file the project reads and writes, and which script produces it |
| [hardware_and_compute.md](hardware_and_compute.md) | the machine, and measured run times of every stage |
| [reproduction.md](reproduction.md) | commands to reproduce each result, in order |
| [decisions/](decisions) | design decisions, each with the measurement that forced it |
