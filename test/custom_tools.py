"""A custom tool, loaded through `[tools] custom_module = test/custom_tools.py`.

The framework imports this file and calls register(registry). Add as many tools as you like,
then list their names in `[tools] enabled`.
"""


def register(registry):
    @registry.register(
        "word_count",                                   # tool name the model calls
        "Count the words and characters in a text.",    # description shown to the model
        {"text": "the text to analyse"},                # argument name -> short meaning
    )
    def word_count(text: str):
        # return a string (or anything str()-able); raise an exception to report an error to the model
        return f"{len(text.split())} words, {len(text)} characters"
