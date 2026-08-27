"""SmartReferee: detecting traveling violations in basketball footage.

The pipeline runs in stages, each one reading the previous stage's manifest:

``ingestion``     source video -> play-level clips + a manifest   (implemented)
``annotation``    clips -> event-level labels                     (next)
``pose``          clips -> per-frame keypoints
``features``      keypoints -> foot-contact and gather features
``classifier``    features -> travel / legal, plus a confidence

Only ingestion exists so far. It is the stage everything else inherits its
correctness from: every later stage addresses frames by index, so a clip whose
frame 0 is not the frame that was asked for corrupts every label made against it.
See :mod:`smartref.timing` and :mod:`smartref.video` for how that is protected.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
