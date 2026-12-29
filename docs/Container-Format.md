# SDMLX-Container, Version 1

Ein Container ist ein Ordner `<Name>.sdmlx` unter `models/SDMLX`. Er enthält ein Modell mit allem, was dazugehört, und
erscheint im Loader als ein Eintrag.

## Wann ein Container, wann nicht

- **Einzelne Modelldatei:** kein Container. Der Loader lädt sie direkt aus `diffusion_models` oder `checkpoints`. Das gilt auch für SDXL.
- **Mehrere Teile:** Container.
- **LoRAs:** gehören in den Workflow, nie in den Container.

## Regeln

1. Alle Pfade sind relativ zum Container und bleiben in ihm. Keine absoluten Pfade, keine Links nach außen.
2. Dateien werden unverändert übernommen: gleiche Genauigkeit (FP8 bleibt FP8), gleiche Tensornamen.
3. Kopiert wird als APFS-Klon, wenn Quelle und Ziel auf derselben APFS-Platte liegen (kostet keinen Platz), sonst normal.
4. Erst in einen versteckten Ordner daneben schreiben, dann umbenennen. Vorhandene Container werden nie überschrieben.
5. Eine höhere `version` als bekannt wird abgelehnt.

## manifest.json

```json
{
  "format": "sdmlx-container",
  "version": 1,
  "family": "moss",
  "parts": {
    "model": "model/modell_fp8.safetensors",
    "text_encoder": "text_encoder/encoder.safetensors",
    "vae": "vae/vae.safetensors"
  }
}
```

- `family`: `moss`, `qwen21`, `zimage`, `flux2`, `krea2`, `ltx2`
- `parts`: eine Datei oder ein Ordner je Teil. Pflicht ist nur `model`.
  - `text_encoder`, `vae`: fehlen sie, sucht der Loader sie in `models/text_encoders` und `models/vae`.
  - `upscaler`: nur `ltx2` (Latent-Upscaler, Dateiname beginnt mit `spatial_upscaler`).
  - Bei `ltx2` ist `model` ein ComfyUI-Checkpoint oder der Ordner eines bisherigen SDMLX-LTX-Pakets.
- Bei MLX-quantisierten Dateien liegt `quantize_config.json` oder `config.json` daneben.

Die bisherigen Paketformate bleiben lesbar, neu geschrieben wird nur dieses Format.
Umsetzung in der Swift-App: `Sources/ComfySwiftServer/Container.swift`.
