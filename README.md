<h1 align="center"><img src="assets/mark.svg" width="39" alt="" align="absmiddle"> RGraph-Eval</h1>

<p align="center"><strong>Task-Grounded Scene Graphs for Evaluating Robot Video Generation</strong></p>

<p align="center">
  Aleksandr&nbsp;Lazarev<sup>1,2</sup> &nbsp; Sofia&nbsp;Zimina<sup>1</sup> &nbsp; Roman&nbsp;Kuznetsov<sup>1</sup><br>
  Tatiana&nbsp;Zemskova<sup>1,2</sup> &nbsp; Iaroslav&nbsp;Koshelev<sup>3</sup> &nbsp; Dmitry&nbsp;Yudin<sup>1,2</sup><br>
  <sub>¹ MIRAI &nbsp; · &nbsp; ² AXXX &nbsp; · &nbsp; ³ AI Foundation and Algorithm Lab</sub>
</p>

<p align="center">
  <a href="https://github.com/SashaDance/rgraph-eval"><img src="assets/code.svg" alt="Code on GitHub" height="30"></a>
  <a href="https://arxiv.org/abs/2610.31121"><img src="assets/arxiv.svg" alt="arXiv 2610.31121" height="30"></a>
</p>

<p align="center">
  <img src="assets/comparison.gif" width="100%" alt="Two synchronized 3D reconstructions. The reference robot moves the bowl onto the napkin. The generated robot pulls the napkin instead."><br>
  <strong>“Place the bowl on the napkin.”</strong> The reference robot moves the bowl. Video generation model moves the napkin.
</p>

## Abstract

A generated robot video can look convincing even when the robot picks up the wrong object. RGraph-Eval builds a temporal scene graph for each video and its reference demonstration. The score combines three measures of agreement — visible objects, the order of relation changes, and the shape of the manipulated object’s 3D path. The graphs show where the two executions diverge.

![From the initial frame and task to object masks, scene graphs and a comparison of the two videos.](assets/graphical_abstract.png)

## Quick start

[Scene graph pipeline](pipeline/) · [Object matching](rgraph_eval/matching.py) · [Scoring](rgraph_eval/score.py)

Use Docker with the NVIDIA Container Toolkit. We recommend an 80 GB GPU for the full pipeline. Set `HF_TOKEN` for Qwen access and choose a workspace for the model weights and outputs.

```bash
export RGRAPH_WORK="/path/to/rgraph-work"
./run.sh build
./run.sh download-qwen
```

Put both videos in `$RGRAPH_WORK/inputs/`. Under `$RGRAPH_WORK/models/`, add `sam3.pt`, `sam2.1_hiera_large.pt` and the DA3 files `da3/model.safetensors` and `da3/config.json`.

```bash
./run.sh evaluate reference.mp4 prediction.mp4 "Place the bowl on the napkin" run01
```

The command prints the score as JSON and saves both graphs in `$RGRAPH_WORK/runs/run01/`. Choose a fresh name for each run.

## BibTeX

```bibtex
@misc{lazarev2026rgraphevaltaskgroundedscenegraphs,
  title         = {RGraph-Eval: Task-Grounded Scene Graphs for Evaluating Robot Video Generation},
  author        = {Aleksandr Lazarev and Sofia Zimina and Roman Kuznetsov and
                   Tatiana Zemskova and Iaroslav Koshelev and Dmitry Yudin},
  year          = {2026},
  eprint        = {2610.31121},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2610.31121}
}
```
