import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)      # remove URLs
    text = re.sub(r"\W", " ", text)          # remove special chars
    text = re.sub(r"\s+", " ", text).strip() # remove extra spaces
    return text
