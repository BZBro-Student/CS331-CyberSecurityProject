import asyncio
import tornado

from ..email_parse import Email
from ..prediction import PhishingPredictor

class MainHandler(tornado.web.RequestHandler):
    def __init__(self, application, request):
        super().__init__(application, request)
        self.predictor = PhishingPredictor()

    def get(self):
        fd = open("./src/frontend/index.html", "r")
        self.write(fd.read())
        self.flush()
        self.set_status(200)
        self.finish()

    def post(self):
        fd = open("./src/frontend/result.html", "r")
        template = tornado.template.Template(fd.read())
        sender = self.get_body_argument('sender')
        subject = self.get_body_argument('subject')
        body = self.get_body_argument('body')
        email = Email(body, sender, subject)
        score = self.predictor.predict_email(email)
        content = template.generate(score=score)
        self.write(content)
        self.flush()
        self.set_status(200)
        self.finish()

class CSSHandler(tornado.web.RequestHandler):
    def get(self):
        fd = open("./src/frontend/index.css", "r")
        self.set_header("Content-Type", "text/css")
        self.write(fd.read())
        self.flush()
        self.set_status(200)
        self.finish()

class JSHandler(tornado.web.RequestHandler):
    def get(self):
        fd = open("./src/frontend/index.js", "r")
        self.set_header("Content-Type", "application/javascript")
        self.write(fd.read())
        self.flush()
        self.set_status(200)
        self.finish()

async def main():
    application = tornado.web.Application([
        (r"/", MainHandler),
        (r"/index.css", CSSHandler),
        (r"/index.js", JSHandler)
    ])
    application.listen(5000)
    print("Server running at http://localhost:5000")
    await asyncio.Event().wait()

if __name__ == "__main__":
    asyncio.run(main())