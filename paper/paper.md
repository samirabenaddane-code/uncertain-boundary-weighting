## Title

Down-Weighting Uncertain Boundaries Did Not Improve Underwater Image Segmentation

## Abstract

Object boundaries are the hardest part of an image to segment, and several recent methods change how much uncertain pixels count during training. We test one such idea on underwater robot imagery: give boundary pixels with high epistemic uncertainty less weight early in training, then restore their full weight. Uncertainty is the mutual information across eight decoder passes with dropout, and the down-weighting fades to zero by 60% of training. We compare eight training conditions on the SUIM dataset, with five random seeds each, the same encoder-decoder and the same training budget. The method did not improve boundaries. Its Boundary IoU was 0.244, against 0.270 for a plain U-Net, a difference of -2.7 points (95% CI -3.7 to -1.7). Against the same dropout network trained with a uniform loss, the difference was -0.1 points (95% CI -0.5 to +0.3). None of our four hypotheses was supported. The weighting was mild: it lowered the average weight of boundary pixels by about 25% at its strongest. An exploratory comparison suggests that dropout itself, and not the weighting, accounts for most of the gap to the plain U-Net. The result covers one network, one dataset and one way of estimating uncertainty.

## Introduction

Semantic segmentation gives a robot a label for every pixel it sees. A standard U-Net [ronneberger2015unet] returns one label map and no estimate of how unsure the model is. Such estimates can be useful in robotics: earlier work has used segmentation uncertainty to choose actions that reduce ambiguity [fang2024embodied] and to plan motion around obstacles [romer2022visionbased].

Uncertainty can also be used during training. Boundary pixels are often ambiguous, so one natural proposal is to let uncertain boundary pixels count less at first. The network would then learn clear interior regions before it faces ambiguous edges. Published work does not agree on whether this is the right direction. Some methods lower the loss in ambiguous areas [siddiqui2025vesselrw] or delay uncertain regions [zhang2026paretoguided, he2026supervisionadaptive]. Others raise the loss on uncertain boundary pixels [ehab2026uncertaintyguided]. A further study warns that attenuated gradients can leave complex boundaries under-fitted [li2026ungap].

We test this proposal in a controlled comparison. The weight comes from epistemic uncertainty, meaning uncertainty about the model itself, estimated with dropout in the decoder. We compare the method with two uniform-loss networks, an aleatoric loss, a distance-based curriculum, and three variants that change one part of the method at a time.

The paper makes three contributions:

- A controlled comparison of eight training conditions that share an encoder-decoder, a data split, batches and a training budget, with five seeds per condition.
- A negative result. Scheduled epistemic down-weighting did not improve boundary segmentation, judged by criteria fixed before the final runs.
- An exploratory look at how strong the weighting was and where accuracy was lost, which points to dropout more than to the weighting.

We do not claim a new or better method. Training interiors before boundaries has already been proposed [zhang2026paretoguided]. No robot or control task was tested.

## Related Work

### Estimating uncertainty in segmentation

Kendall and Gal separate aleatoric uncertainty, which comes from noise in the observations, from epistemic uncertainty, which could be reduced with more data [kendall2017uncertainties]. They also derive a loss in which predicted noise attenuates the training signal. Dropout kept active at test time can be read as approximate Bayesian inference [gal2015dropout]. Bayesian SegNet applies this idea to segmentation and reports that modelling uncertainty improved accuracy for several architectures [kendall2015bayesian]. The Probabilistic U-Net instead learns a distribution over complete segmentations with a conditional variational autoencoder [kohl2018probabilistic]. We use decoder dropout because it needs few changes to the network.

### Learning certain regions first

The closest work to ours is the region-wise curriculum of Zhang et al. [zhang2026paretoguided]. It prioritises certain regions and gradually adds uncertain ones, with a loss that balances interior and boundary regions, and was evaluated on brain tumour segmentation. PaceShift includes pixel-uncertainty weights that reduce the early influence of uncertain regions, as one part of a broader curriculum [he2026supervisionadaptive]. Our distance-based condition is a simplified stand-in for a boundary-later curriculum. It is not a reproduction of either method.

### Raising or lowering the loss on ambiguous pixels

VesselRW uses an uncertainty-weighted loss to prevent overfitting in ambiguous areas when training from sparse vessel annotations [siddiqui2025vesselrw]. UGDA-Net takes the opposite direction, with an entropy-weighted loss that focuses on high-uncertainty boundary pixels in plant seedling images [ehab2026uncertaintyguided]. UnGAP argues that high predicted variance attenuates gradients, so a network may ignore difficult samples and under-fit complex boundaries [li2026ungap]. These studies use different data, networks and uncertainty estimates, so their results cannot settle which direction is better. We compare both directions within one setup.

### Uncertainty in robotics

UncOS generates several segmentation hypotheses with confidence estimates and uses them to select robot actions [fang2024embodied]. Römer et al. use ensembles of segmentation networks to supply probabilistic occupancy information to a motion planner [romer2022visionbased]. Our study stops at the segmentation mask. It does not test whether any condition would help a robot act.

## Method

### Network

All conditions use a U-Net [ronneberger2015unet] whose encoder is a ResNet-18 [he2016resnet] pretrained on ImageNet. The decoder has five blocks with 128, 64, 32, 32 and 16 channels. Each block upsamples by nearest neighbour, joins the matching encoder features, and applies two 3 x 3 convolutions with batch normalisation. The last block also receives a 16-channel branch computed from the image at full resolution, which supplies fine detail. The network has 12.5 million parameters. In the dropout conditions, channel dropout with rate 0.3 follows each of the three deepest decoder blocks. There is no dropout nearer the output. The section on design changes explains this placement.

### Epistemic uncertainty

For each training batch, the encoder runs once and the decoder runs $T = 8$ times with different dropout samples. Let $\mathbf{p}_t(i)$ be the softmax output for pixel $i$ in pass $t$, and let $H$ be the entropy. The raw signal is the mutual information

$$
I(i) = H\left(\frac{1}{T}\sum_{t=1}^{T} \mathbf{p}_t(i)\right) - \frac{1}{T}\sum_{t=1}^{T} H\left(\mathbf{p}_t(i)\right).
$$

It is high when the passes disagree. During these passes, batch normalisation uses its stored statistics, as it does at test time. We divide $I$ by its 95th percentile over the boundary pixels in the batch and cap the result at 1, which gives $u(i) \in [0, 1]$. We scale because the raw values are small: in the first epoch, they averaged about 0.007 nats in the boundary band, so unscaled weights would have stayed close to 1. We use the 95th percentile so that a few extreme pixels do not set the scale. The scaling is relative, so $u$ shows which pixels are most uncertain within a batch and not how uncertain the model is overall. This is a design choice, and we did not compare it with other scalings in the final experiment.

### Scheduled down-weighting

Let $\mathcal{B}$ be the set of pixels within five pixels of a label boundary, measured by chessboard distance. The image edge does not count as a boundary. The band held about 18% of the training pixels. The weight of pixel $i$ at training progress $t \in [0, 1]$ is

$$
w(i) = \begin{cases} 1 - a(t)\,u(i) & i \in \mathcal{B} \\ 1 & \text{otherwise} \end{cases}
\qquad a(t) = \max\left(0,\ 1 - \frac{t}{0.6}\right).
$$

Uncertain boundary pixels therefore count least at the start. From 60% of training onward, every pixel has weight 1. The training loss is a mean over all $N$ pixels in the batch, inside and outside the band:

$$
L = \frac{1}{N}\sum_{i=1}^{N} c_{y_i}\,\frac{w(i)}{\bar{w}}\,\mathrm{CE}(i), \qquad \bar{w} = \frac{1}{N}\sum_{i=1}^{N} w(i).
$$

Here $\mathrm{CE}(i)$ is the cross-entropy at pixel $i$, computed from one further decoder pass with dropout, and $c_{y_i}$ is the class weight of its true label.

Two safeguards apply. No gradient flows through $w$, because the network could otherwise lower its loss by reporting high uncertainty. Dividing by $\bar{w}$ keeps the average weight at 1, so the weighting moves emphasis between pixels without acting as a change in learning rate.

### Compared conditions

Table 1 lists the eight conditions. The plain U-Net and the aleatoric loss use no dropout, and the other six do. The aleatoric loss follows Kendall and Gal [kendall2017uncertainties]: the network also predicts a noise level for each pixel, and the loss averages the softmax over eight noisy copies of the logits. The same averaging is used at test time.

**Table 1.** The eight training conditions. Scheduled conditions use the same $a(t)$.

| Condition | Dropout | Weight in the boundary band |
|---|---|---|
| Plain U-Net | No | 1 |
| Dropout U-Net, uniform loss | Yes | 1 |
| Aleatoric loss | No | 1, with learned loss attenuation |
| Distance-based weighting | Yes | $1 - a(t)\,g$, where $g$ falls from 1 at the boundary to 0.2 at the edge of the band |
| Proposed: scheduled down-weighting | Yes | $1 - a(t)\,u$ |
| Constant down-weighting | Yes | $1 - 0.5\,u$ |
| Epistemic up-weighting | Yes | $1 + a(t)\,u$ |
| Entropy-based weighting | Yes | $1 - a(t)\,e$, where $e$ is predictive entropy, scaled in the same way as $u$ |

## Experiments

### Data

SUIM is a semantic segmentation dataset of underwater images with eight classes: water, divers, plants, wrecks, robots, reefs, fish and the sea floor [islam2020suim]. We used a third-party copy with 1488 training and validation pairs, fewer than the 1525 reported for the dataset. We do not know why it is smaller. We also found that 12 of these images were copies or near copies of test images, and excluded them. This left 1255 training and 221 validation images. The 110 test images were used for scoring only. Images were resized to 256 x 256 pixels.

### Training

All conditions were trained for 30 epochs with AdamW [loshchilov2019adamw], batch size 16 and weight decay 0.0001. The learning rate was 0.001 for new layers and 0.0001 for the pretrained encoder, with cosine decay. Gradients were clipped at norm 1. Augmentation consisted of random crops covering 50% to 100% of each side, horizontal flips with probability 0.5, contrast factors from 0.8 to 1.2, and brightness shifts of up to 0.2 on a 0 to 1 scale. The cross-entropy used class weights equal to the inverse square root of class frequency, the same for every condition. We used the last epoch, without early stopping.

For a given seed, all conditions saw the same batches and augmentations and started from the same shared weights. Each condition was trained with five seeds, 40 runs in total, on one laptop graphics card (NVIDIA RTX 4060, 8 GB). A run with the proposed method took about twice as long as a plain U-Net run. At test time, the dropout conditions average the softmax over eight decoder passes.

### Measures

The primary measure is Boundary IoU [cheng2021boundaryiou], the overlap of the predicted and true boundary strips for each class, with a strip width of five pixels. We also report mean IoU and interior IoU, which leaves out the boundary band. Pixels are pooled over the test set before IoU is computed, and classes are averaged equally. Higher is better for all three.

Expected calibration error (ECE) measures the gap between confidence and accuracy [guo2017calibration]; we use 15 equal-width bins. The area under the risk-coverage curve (AURC) measures how quickly errors fall as uncertain pixels are rejected [geifman2017selective, geifman2019biasreduced]. Lower is better for both. We also report the share of all errors found in the 20% most uncertain pixels, where random ranking would give 20%. For AURC and the error share, pixels are ranked by predictive entropy, which is available for every condition.

### Hypotheses and statistics

We fixed four hypotheses and their criteria before the final runs. They were not publicly registered.

- **H1.** The method gives higher Boundary IoU than uniform-loss training, without lowering mean IoU by more than 0.5 points.
- **H2.** It gives higher Boundary IoU than both constant down-weighting and up-weighting, with ECE no worse than either.
- **H3.** It gives higher Boundary IoU than distance-based weighting, entropy-based weighting and the aleatoric loss.
- **H4.** It gives lower AURC than the dropout U-Net with a uniform loss.

Differences are paired by seed. We report 95% confidence intervals from the t distribution and two-sided paired t-tests, with Holm correction over the seven comparisons for each measure. We call a difference reliable when its Holm-corrected p value is below 0.05. The intervals are not corrected. One IoU point is 0.01.

The t-test assumes that the paired differences are roughly normal, which five values cannot confirm. We therefore also ran an exact sign-flip test, which does not assume normality. With five seeds, its two-sided p value cannot fall below 0.0625, so it cannot reach the 0.05 threshold. We added this check after seeing the results, and report it beside the planned tests.

## Design Changes During Validation Trials

The method changed before the final runs, and the changes matter for how the result should be read. Our first proposal placed the stochastic part after the final upsampling layer. In a trial with a small network trained from scratch, dropout in that position gave a poor signal: the 20% most uncertain pixels held 15% of the errors, fewer than random ranking would find. That network was also weak overall, with a validation mean IoU of 0.23.

We then switched to a pretrained encoder and compared four dropout settings for eight epochs each. Dropout of 0.3 in the three deepest decoder blocks was chosen. In a 30-epoch validation run with this setting, the 20% most uncertain pixels held 40% of the errors. Plants and robots still scored zero IoU in that run, so we added class weights to every condition.

All of these choices used validation images and one seed. The test images were not used. The trials do not show that dropout near the output fails in general, because that placement was tested alone only with the weak network. They do mean that the final method differs from the first proposal.

## Results

Table 2 and Figure 1 show the scores for all conditions. The plain U-Net and the aleatoric loss had the highest Boundary IoU and mean IoU. The proposed method ranked fifth on both.

**Table 2.** Scores on the 110 SUIM test images, mean (standard deviation) over five seeds. Higher is better for IoU. Lower is better for ECE and AURC.

| Condition | Boundary IoU | Mean IoU | Interior IoU | ECE | AURC |
|---|---|---|---|---|---|
| Aleatoric loss | 0.271 (0.004) | 0.651 (0.009) | 0.739 (0.011) | 0.021 (0.006) | 0.0379 (0.0031) |
| Plain U-Net | 0.270 (0.005) | 0.648 (0.009) | 0.739 (0.013) | 0.024 (0.007) | 0.0379 (0.0029) |
| Epistemic up-weighting | 0.252 (0.005) | 0.634 (0.019) | 0.725 (0.025) | 0.018 (0.006) | 0.0389 (0.0022) |
| Dropout U-Net, uniform loss | 0.245 (0.003) | 0.627 (0.018) | 0.718 (0.021) | 0.021 (0.008) | 0.0392 (0.0026) |
| **Proposed** | 0.244 (0.004) | 0.626 (0.014) | 0.717 (0.019) | 0.020 (0.005) | 0.0405 (0.0021) |
| Constant down-weighting | 0.240 (0.005) | 0.622 (0.020) | 0.713 (0.023) | 0.021 (0.005) | 0.0405 (0.0027) |
| Distance-based weighting | 0.238 (0.012) | 0.605 (0.044) | 0.688 (0.057) | 0.022 (0.007) | 0.0413 (0.0026) |
| Entropy-based weighting | 0.232 (0.014) | 0.604 (0.058) | 0.689 (0.077) | 0.023 (0.010) | 0.0401 (0.0012) |

![Boundary IoU and mean IoU for each condition](charts/iou_by_method.png)

**Figure 1.** Boundary IoU and mean IoU for each condition. Dots are the five seeds and bars are their means. The axes do not start at zero.

Table 3 and Figure 2 give the planned comparisons for Boundary IoU.

**Table 3.** Boundary IoU of the proposed method minus each other condition, in IoU points, paired by seed. Negative values mean the proposed method was worse.

| Compared with | Difference | 95% CI | Holm p |
|---|---|---|---|
| Plain U-Net | -2.66 | -3.67 to -1.66 | 0.011 |
| Dropout U-Net, uniform loss | -0.10 | -0.47 to +0.27 | 0.894 |
| Epistemic up-weighting | -0.85 | -1.32 to -0.38 | 0.037 |
| Constant down-weighting | +0.42 | -0.00 to +0.84 | 0.206 |
| Aleatoric loss | -2.76 | -3.64 to -1.88 | 0.007 |
| Distance-based weighting | +0.53 | -1.21 to +2.27 | 0.894 |
| Entropy-based weighting | +1.15 | -0.26 to +2.56 | 0.258 |

![Boundary IoU difference between the proposed method and each other condition](charts/paired_boundary_difference.png)

**Figure 2.** Boundary IoU of the proposed method minus each other condition. Blue shows the mean and 95% interval, grey dots show each seed. Values left of zero mean the proposed method was worse.

**H1 is rejected.** The proposed method had lower Boundary IoU than the plain U-Net in all five seeds. Against the dropout U-Net with a uniform loss, which differs only in the weighting, there was no reliable difference. Mean IoU was 2.2 points lower than for the plain U-Net, but that difference was not reliable (95% CI -4.6 to +0.2, Holm p = 0.347).

**H2 is not supported.** Up-weighting, the opposite strategy, had higher Boundary IoU than the proposed method in all five seeds. The small lead over constant down-weighting was not reliable.

**H3 is not supported.** The aleatoric loss scored higher in all five seeds. This comparison also differs in dropout, so it does not isolate the kind of uncertainty. The proposed method did not reliably beat distance-based or entropy-based weighting.

**H4 is not supported.** AURC was 0.0014 higher than for the dropout U-Net with a uniform loss (95% CI -0.0017 to +0.0044), so there was no reliable difference.

ECE showed no reliable difference between the proposed method and any other condition.

The three reliable differences in Table 3 depend on the normality assumption. In the exact sign-flip test, each gives the smallest possible p value, 0.0625. Each also has the same sign in all five seeds, and the mean changes little when any one seed is left out. For the plain U-Net, the difference then ranges from -2.98 to -2.45 points.

## Exploratory Analysis

We chose the analyses in this section after seeing the test results. Their intervals and p values are not corrected, and they should be read as leads for further work.

**Strength of the weighting.** Table 4 gives the average weight in the boundary band, taken from the training logs. The proposed method lowered it to 0.75 in the first epoch and 0.86 by epoch 10. The average scaled uncertainty in the band was only about 0.26 in the first epoch, so the average weight stayed well above zero even when $a(t)$ was close to 1. Distance-based and entropy-based weighting lowered the average much further early in training, and neither scored higher in Boundary IoU than the proposed method. They also use different signals, so this does not show what a stronger epistemic weighting would do.

**Table 4.** Average weight in the boundary band before division by the batch mean, over five seeds. A value of 1 means no change.

| Condition | Epoch 1 | Epoch 3 | Epoch 6 | Epoch 10 | Epoch 14 |
|---|---|---|---|---|---|
| **Proposed** | 0.75 | 0.76 | 0.80 | 0.86 | 0.93 |
| Constant down-weighting | 0.88 | 0.86 | 0.86 | 0.86 | 0.85 |
| Distance-based weighting | 0.39 | 0.46 | 0.56 | 0.70 | 0.84 |
| Entropy-based weighting | 0.07 | 0.34 | 0.53 | 0.70 | 0.85 |
| Epistemic up-weighting | 1.23 | 1.24 | 1.21 | 1.15 | 1.08 |

**Dropout.** The dropout U-Net with a uniform loss had lower Boundary IoU than the plain U-Net (-2.6 points, 95% CI -3.5 to -1.6). This is close to the gap between the proposed method and the plain U-Net. It suggests that most of the loss came with dropout and not with the weighting.

**Direction of weighting.** Up-weighting scored 0.7 points above the dropout U-Net with a uniform loss (95% CI 0.2 to 1.3, p = 0.020). It remained below the plain U-Net.

**Aleatoric loss.** The aleatoric loss and the plain U-Net did not differ reliably in Boundary IoU (+0.1 points, 95% CI -0.6 to +0.7).

**Plants.** All six dropout conditions scored zero IoU on plants for the same seed, and constant down-weighting did so for a second seed as well. The two conditions without dropout never scored zero. Leaving plants out did not change the main finding: the proposed method was still 2.7 points below the plain U-Net (95% CI -3.6 to -1.9).

**Quality of the uncertainty signal.** For the proposed method, mean mutual information on validation images was 0.027. It rose to 0.056 with heavy blur, and to 0.044 both with swapped colour channels and with inverted images, and it rose in every seed. On the test images, the 20% most uncertain pixels held 47% of the errors when ranked by mutual information and 60% when ranked by predictive entropy. The signal therefore carries information about errors, but less than predictive entropy does.

## Discussion

In this setup, the weighting itself had little measurable effect. The interval against the matching uniform-loss network excludes a gain in Boundary IoU larger than about 0.3 points. The uncertainty signal did locate errors better than chance, so an uninformative signal is not a sufficient account of the result. A useful uncertainty map did not translate into a useful loss weight.

The strength of the weighting limits what this shows. The method lowered the average boundary weight by only about a quarter at its strongest, and that reduction faded by 60% of training. We therefore tested a mild form of the idea. The result does not rule out an effect from stronger epistemic weighting, although the two conditions with stronger early down-weighting gave no sign of one.

The result is consistent with the warning that attenuated gradients can under-fit boundaries [li2026ungap], and with work that raises the loss on uncertain boundaries [ehab2026uncertaintyguided]. It does not confirm either explanation. We did not measure gradients or under-fitting, and up-weighting still scored below the plain U-Net.

The result does not contradict the curriculum of Zhang et al. [zhang2026paretoguided]. Their loss, labels, data and network differ from ours, and our distance-based condition is only a simplified stand-in.

The apparent cost of dropout differs from the accuracy gain reported for Bayesian SegNet [kendall2015bayesian]. Several things could contribute, such as the narrow decoder, the dropout rate, the short training schedule or the pretrained encoder. We tested none of them. A practical consequence is that a dropout-based method should be compared with both a dropout network and a network without dropout. With only the dropout baseline, our method would have looked neutral, and the gap to the plain U-Net would have gone unseen.

For robot perception, the study supports only modest advice. An uncertainty map that finds errors at test time [fang2024embodied, romer2022visionbased] should not be assumed to help as a training weight; the two uses need separate tests. Adding dropout to obtain such a map may also cost accuracy, which should be measured before the map is relied on. Whether either effect changes what a robot does remains untested.

## Limitations

The study uses one dataset, one network and five seeds. The seeds vary the training and not the test images, so the intervals do not cover uncertainty about other images. With five seeds, small effects can be missed, statistical significance rests on the normality assumption of the t-test, and "no reliable difference" does not mean that two conditions are equal.

The final design was chosen with one validation seed, and the stochastic part moved from its first proposed position. Settings such as the band width, dropout rate, uncertainty scaling and number of passes were not varied in the final experiment. Only one annealing schedule was tested, and its end point at 60% of training was a choice we did not check against others. Other settings, including a stronger weighting, could give different results.

The plain U-Net and the aleatoric loss use no dropout, while the proposed method does. Comparisons with those two conditions therefore mix the effect of the weighting with the effect of dropout. The distance-based condition is not a reproduction of published work, and no published method was run with its original code.

The data came from a third-party copy that is smaller than the published dataset. Plants were learned unreliably, and robots make up less than 1% of pixels. The unfamiliar images were altered SUIM images, not images from another setting. No robot or control task was tested, so the study says nothing about safer robot behaviour.

The test images have now been used. A changed method would need new test data for a fair comparison.

## Conclusion

Giving uncertain boundary pixels less weight early in training did not improve segmentation of underwater images in our setup. It made no reliable difference compared with the same dropout network, and both scored below a plain U-Net. The weighting we tested was mild, so the result applies to this form of the method and not to every way of down-weighting uncertain boundaries. The strength and direction of the weighting, and the cost of dropout, remain open questions. Testing them fairly will need new test data.

## Reproducibility

The code, data split, settings, seeds, trained models and per-run scores are publicly available. The link is left out of this anonymous draft. The method, training and measure sections give the settings used in the final runs. AI tools were used to write the experiment code, analyse the results and prepare this draft.
