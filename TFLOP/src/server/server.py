import asyncio
import tornado
import json

from ..email_parse import Email
from ..prediction import PhishingPredictor

class MainHandler(tornado.web.RequestHandler):
    def get(self):
        fd = open("./src/frontend/index.html", "r")
        self.write(fd.read())
        self.flush()
        self.set_status(200)
        self.finish()
        

class EmailHandler(tornado.web.RequestHandler):
    def __init__(self, application, request):
        super().__init__(application, request)
        self.predictor = PhishingPredictor()

    def post(self):
        requestArgs = json.loads(self.request.body)
        
        emailArgs = requestArgs['email']
        sender = emailArgs['sender']
        subject = emailArgs['subject']
        body = emailArgs['body']
        email = Email(body, sender, subject)

        weightArgs = requestArgs['weights']

        score = self.predictor.predict_email(email, weightArgs)
        self.write(score)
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
        (r"/email", EmailHandler),
        (r"/index.css", CSSHandler),
        (r"/index.js", JSHandler)
    ])
    application.listen(5000)
    print("Server running at http://localhost:5000")
    await asyncio.Event().wait()

if __name__ == "__main__":
    asyncio.run(main())