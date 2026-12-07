# email.py

from urllib.parse import urlparse

class Email:
    def __init__(self, body: str, sender: str, subject: str | None):
        self.body = body
        self.sender = sender
        self.subject = subject
        self.urls = self._extract_urls(body)

    def _extract_urls(body: str):
        urls = []
        for token in body.split():
            parsed = urlparse(token)
            if parsed.scheme and parsed.netloc:
                urls.append(token)
        return urls

