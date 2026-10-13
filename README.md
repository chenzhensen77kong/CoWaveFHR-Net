<div align="center">

# CoWaveFHR-Net

### Baseline and events. Better understood together.

Mutual prompt-guided collaborative learning for baseline estimation and acceleration/deceleration segmentation in fetal heart rate signals.

Zhensen Chen · Wenbin Luo · Jiawei Chen · Yaosheng Lu · Jiawei Su

[Paper](docs/assets/CoWaveFHR-Net-paper.pdf) · [Model code](CoWaveFHR-Net.py) · [Project page source](docs/index.html)

</div>

## Method

CoWaveFHR-Net jointly estimates the FHR baseline and segments acceleration/deceleration events. A shared wavelet encoder captures global trends and local variations, while two task-specific branches exchange prompts to refine their predictions.

![CoWaveFHR-Net architecture](docs/assets/architecture.jpg)

1. **Wavelet encoding:** separate slow-varying trends from transient details.
2. **Dual prediction:** produce a coarse baseline and event map.
3. **Mutual guidance:** exchange task-specific prompts between branches.
4. **Residual refinement:** use the signal-to-baseline deviation to guide event segmentation.

## Baseline and events

The baseline provides a reference for identifying transient accelerations and decelerations. Their residual makes these deviations explicit.

![FHR baseline, Acc/Dec events and residual](docs/assets/signal-overview.png)

<sub>Figures from the supplied manuscript. Click an image to view its full resolution.</sub>
