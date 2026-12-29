"""
🎥 Aioli Film Grain (cle "AioliFilmGrain", API V3).

Grain de pellicule, different a chaque image, de meme aspect a toute
definition. Calcul : film_grain_core.py. A poser en dernier, apres
l'agrandissement (un upscaler prend le grain pour un defaut).
"""

import comfy.model_management
import comfy.utils
from comfy_api.latest import io

from .film_grain_core import FILMS, add_grain


class AioliFilmGrain(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AioliFilmGrain",
            display_name="🎥 Aioli Film Grain",
            category="Aioli Nodes",
            description="Film grain for images and video, set by published film data: new grain on every "
                        "frame, same look at any resolution. Use it last, after the upscale.",
            inputs=[
                io.Image.Input("image"),
                io.Combo.Input("film", options=list(FILMS),
                               tooltip="Vision3 500T: cinema negative, Super 35. Tri-X 400: black-and-white grain "
                                       "(the image keeps its colours). Velvia 100: very fine slide film. "
                                       "Blender Super 35: matches Blender's own Film Grain (Super 35 mm, 0.6)."),
                io.Float.Input("strength", default=1.0, min=0.0, max=3.0, step=0.05,
                               tooltip="0 = untouched. 1 = the real film (Blender Super 35: same grain as Blender). "
                                       "Grain looks stronger in motion: try 0.5 for a calmer video."),
                io.Float.Input("size", default=1.0, min=0.3, max=5.0, step=0.05,
                               tooltip="1 = the film's own format. 2 on Vision3 = Super 16. "
                                       "Scales with the image: same look in HD, 4K or 8K."),
                io.Float.Input("color", default=1.0, min=0.0, max=2.0, step=0.05,
                               tooltip="0 = grey grain, 1 = natural, above = more coloured. "
                                       "Hardly changes the visible strength. No effect on Tri-X."),
                io.Int.Input("seed", default=0, min=0, max=0x7fffffff, control_after_generate=False,
                             tooltip="Another run of grain, same look. Every frame already gets its own grain."),
            ],
            outputs=[io.Image.Output(display_name="image")],
        )

    @classmethod
    def execute(cls, image, film, strength, size, color, seed) -> io.NodeOutput:
        bar = comfy.utils.ProgressBar(image.shape[0])

        def on_frame(i, n):
            bar.update_absolute(i, n)
            comfy.model_management.throw_exception_if_processing_interrupted()

        return io.NodeOutput(add_grain(image, film, strength, size, color, seed,
                                       comfy.model_management.get_torch_device(), on_frame))
