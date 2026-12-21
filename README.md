# Mifjpn-pt-addon — Bedrock Edition Shader Module

![Platform](https://img.shields.io/badge/Minecraft-Bedrock_26.0%2B-2ea44f?style=flat-square)
![Engine](https://img.shields.io/badge/RenderDragon-Deferred_%26_Forward-007ec6?style=flat-square)
![Pipeline](https://img.shields.io/badge/Pipeline-Pure--CPU_Procedural-blueviolet?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

Standalone **RenderDragon shader & atmosphere module (`Mifjpn-PT-Bedrock-Shader.mcpack`)** ported from [`Mifjpn-PT`](https://github.com/mifjpn/mifjpn-pt) optical constants for **Minecraft Bedrock Edition 26.0+** (Windows Desktop & Mobile ARM). Contains zero external binary block textures and zero audio files.

Java版 [`Mifjpn-PT`](https://github.com/mifjpn/mifjpn-pt)（単層標準版）の光学定数・トーンマップ・チャップマン球面大気散乱を統合版（RenderDragon）向けに移植した、音声やブロックテクスチャを含まない**純粋なシェーダー専用モジュール**です。

---

## Repository Structure / リポジトリ構成

~~~text
mifjpn-pt-addon/
├── Mifjpn-PT-Bedrock-Shader/        # Unpacked RenderDragon shader pack source tree
│   ├── atmospherics/                # Rayleigh / Mie / horizon atmosphere JSON
│   ├── color_grading/               # Hable / Filmic color grading & saturation JSON
│   ├── fogs/                        # Biome & dimension volumetric scattering fogs
│   ├── lighting/                    # Overworld (-35 deg orbital offset), Nether, End lighting
│   ├── pbr/                         # Default MER roughness fallbacks
│   ├── point_lights/                # Torch (#FF8538) & block light color temperatures
│   ├── textures/environment/        # Procedural Chapman sky cubemap, sun, moon, clouds, end_sky
│   ├── water/                       # Beer-Lambert water waves & caustics
│   ├── biomes_client.json           # Per-biome water absorption & fog bindings
│   ├── manifest.json                # Bedrock PBR capability resource manifest
│   └── pack_icon.png                # Procedural sunset ocean icon
├── Mifjpn-PT-Bedrock-Shader.mcpack  # Ready-to-install Bedrock package
├── build_pt_shader_addon.py         # Pure-CPU procedural generator & packager (NumPy / Pillow)
├── LICENSE                          # MIT License
└── README.md
~~~

---

## Recommended Load Order / 推奨ロード順

~~~text
[Top / 優先度:高]
  ├── Mifjpn-PT-Bedrock-Shader.mcpack  <-- This Shader Module
  ├── Mifjpn-x64-FastLeaves.mcpack     <-- Optional Leaf Overlay
  └── Mifjpn-x64-Texture.mcpack        <-- Base 64x PBR Textures (_mer / _normal)
[Bottom / 優先度:低]
~~~

---

## Build from Source / ビルド方法

~~~powershell
pip install --upgrade pillow numpy
python .\build_pt_shader_addon.py
~~~

---

## License

Distributed under the **MIT License**.
