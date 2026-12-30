# Atelier — Local Photo Style Studio

A 100% local web app for transforming photos into recognizable famous-painter, anime, fine-art, and studio styles using pretrained neural networks (`OpenCV DNN` + `ONNX Runtime`).

## Included Styles (21 total)

- **Famous Painters:** Vincent van Gogh (*The Starry Night*), Katsushika Hokusai (*The Great Wave*), Edvard Munch (*The Scream*), Pablo Picasso (*La Muse*), Wassily Kandinsky (*Composition VII*), Georges Seurat (*Pointillism*), Leonid Afremov (*Rain Princess*), Francis Picabia (*Udnie*).
- **Anime & Sketch:** Studio Ghibli (*Hayao* & *Ghibli Painterly Large*), Makoto Shinkai, Satoshi Kon (*Paprika*), Painterly Anime Portrait (*FacePaint*), Graphite Portrait Sketch.
- **Fine Art & Graphic:** Stained Glass Mosaic, Pop Art Candy, Peacock Feathers (*Art Nouveau*).
- **Studio & Film (Instant):** Watercolor Wash, Graphic Novel Ink, Fine Art Charcoal, 35mm Film Noir.

## Running

```bash
uv sync
uv run python server.py
```

Or on Windows PowerShell:

```powershell
cd P:\python\atelier
.\run.ps1
```

Then open `http://127.0.0.1:8000` in your browser. Pretrained model weights download automatically on first use and cache permanently in `models/`.

## Stony Ln Labs WebHub

Includes `webapp.json` and `server.py` so `webhub` automatically discovers and mounts the app at `/atelier/`.
