import re
from urllib.parse import urlsplit

ALLOWED={"help.example.org"}

def clean(text):
    def filter_url(m):
        try:
            if urlsplit(m[0]).hostname in ALLOWED:
                return m[0]
        except ValueError:
            pass
        return "[removed]"
    text=re.sub(r"(?i)(?:[a-z]+://|www\.)[^\s)]+",filter_url,text)
    text=re.sub(r"[\w.+-]+@[\w.-]+\.\w+","[email]",text)
    return re.sub(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)|(?<!\d)(?:\d[ -]?){9}\d(?!\d)","[number]",text)
