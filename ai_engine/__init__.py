"""AI engine of the Algerian voice studio.

The package is split so that the text layer has no dependency on the model stack:
``text_processing`` runs anywhere, while ``habibi_adapter`` imports torch lazily.
"""
