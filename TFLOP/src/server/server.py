import asyncio
import tornado

class MainHandler(tornado.web.RequestHandler):
    def get(self):
        fd = open("./src/frontend/index.html", "r")
        self.write(fd.read())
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

async def main():
    application = tornado.web.Application([
        (r"/", MainHandler),
        (r"/index.css", CSSHandler),
    ])
    application.listen(5000)
    print("Server running at http://localhost:5000")
    await asyncio.Event().wait()

if __name__ == "__main__":
    asyncio.run(main())