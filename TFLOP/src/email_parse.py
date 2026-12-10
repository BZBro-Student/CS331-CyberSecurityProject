# email.py

from urllib.parse import urlparse

class Email:
    def __init__(self, body: str, sender: str, subject: str | None):
        self.body = body
        self.sender = sender
        self.subject = subject
        self.urls = 0 if len(self._extract_urls(body)) == 0 else 1

    def _extract_urls(self, body: str):
        urls = []
        for token in body.split():
            parsed = urlparse(token)
            if parsed.scheme and parsed.netloc:
                urls.append(token)
        return urls

