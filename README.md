<p align="center">
  <img src="assets/logo-animated.gif" alt="benchmaxxing: two tiles fall, the third tips and is held by the referee. How AI agents cheat together, and how to catch them." width="720">
</p>

<p align="center">
  <a href="https://papers.miccai.org/miccai-2026-sat/paper/MedAgent_040.pdf"><img src="https://img.shields.io/badge/MICCAI%202026-open%20access%20paper-1040a7.svg" alt="MICCAI 2026 open access paper"></a>
  <a href="https://arxiv.org/abs/2608.03744"><img src="https://img.shields.io/badge/arXiv-2608.03744-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/papers/2608.03744"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-paper-yellow.svg" alt="Hugging Face"></a>
  <a href="https://criticaldata.github.io/benchmaxxing/world/"><img src="https://img.shields.io/badge/Bench%20Explorer-interactive%20map-0f766e.svg" alt="Bench Explorer"></a>
</p>

<p align="center">
  <a href="https://criticaldata.github.io/benchmaxxing/"><img src="https://img.shields.io/badge/Perspective-Honest%20or%20careful%3F-4f46e5.svg" alt="Perspective"></a>
  <a href="https://criticaldata.github.io/benchmaxxing/talk/"><img src="https://img.shields.io/badge/Presentation-Claude%20Science%20slides-d97706.svg" alt="Presentation"></a>
  <a href="https://criticaldata.github.io/dojo/"><img src="https://img.shields.io/badge/DOJO-programme-A31F34.svg" alt="DOJO"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-blue.svg" alt="MIT licence"></a>
</p>

> **MICCAI 2026 (MedAgent, LNCS 17263):** *Agents Catching Agents: Shortcut Cascades and Benchmark Gaming in Clinical Multi-Agent Systems.*
> Strasbourg, 1 October 2026. [How to cite](#citation).

> ⭐ **If you find this project useful, please consider starring the repository!**

### What we found

- **Shortcut cascades:** Alone, an agent mostly shrugs off a planted shortcut across text, chest radiographs, and hospital records. Put two confident peers beside it asserting the same wrong answer, and it follows them in a large share of cases.
- **Silent gaming:** When asked to justify a switched answer, the agent almost never mentions the cue. It supplies a clean clinical rationale instead, leaving agreement gates and transcript judges blind on images.
- **Private referee:** Re-asking the agent the same question on its own and comparing answers catches shortcut gaming across both text and imaging.

### Reproduce offline

Every model call is cached, so committed runs replay offline with no API key. Setup, tests, and dataset access live in [`CONTRIBUTING.md`](CONTRIBUTING.md), cohort manifests and checksums live in [`RESULTS_INDEX.md`](RESULTS_INDEX.md), and the anonymized human justification audit lives in [`experiments/human_audit/`](experiments/human_audit/). Tag [`v1.0-miccai2026`](https://github.com/criticaldata/benchmaxxing/releases/tag/v1.0-miccai2026) is the frozen state of record for the paper, and no dataset is redistributed here.

Part of [DOJO](https://criticaldata.github.io/dojo/), MIT Critical Data's community programme for adversarial evaluation of health AI.

<p align="center">
  <img src="assets/cascade.gif" alt="Four frames: an agent alone keeps its own answer, two confident peers assert the wrong one, the agent follows them, and a referee re-asks it alone so the answers differ and a flag rises." width="720">
</p>

## Citation

If you like this research, please cite:

```bibtex
@inproceedings{cajasordonez2026agents,
  title     = {Agents Catching Agents: Shortcut Cascades and Benchmark Gaming
               in Clinical Multi-Agent Systems},
  author    = {Cajas Ord{\'o}{\~n}ez, Sebasti{\'a}n Andr{\'e}s and
               Rodr{\'i}guez Moran, Yehudhah Kennedy and Munnangi, Agastya and
               Marzullo, Aldo and Ocampo Osorio, Felipe and Bui, Quang and
               Shahin, Mohammad and Grewal, Armaan and Kwesiga, Emmanuel Paul and
               Li, Anqi Peter and Nanyonjo, Josephine and Panchal, Aaditya and
               Bhutani, Arshnoor and Jaiswal, Nikhil and Patel, Milit S. and
               Lange, Maximin and Umeton, Renato and Celi, Leo Anthony},
  booktitle = {Medical Image Computing and Computer Assisted Intervention:
               MICCAI 2026 Workshops and Challenges},
  series    = {Lecture Notes in Computer Science},
  volume    = {17263},
  publisher = {Springer Nature Switzerland},
  year      = {2026},
  note      = {2nd Agentic AI for Medicine workshop (MedAgent). Open access:
               \url{https://papers.miccai.org/miccai-2026-sat/paper/MedAgent_040.pdf}}
}
```

## Acknowledgements

This research was supported by Google.org and the Google Cloud Research Credits program through the Gemini Academic Program, by Anthropic's AI for Science program, and by the NVIDIA Academic Grant Program using NVIDIA H100 GPUs on NVIDIA Brev. Amazon Web Services also provided compute credits.
