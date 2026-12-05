"""开发/容器入口：python wsgi.py。"""

from app.routes import create_app

app = create_app()

if __name__ == "__main__":
    # 试跑页使用 Flask 内置多线程开发服务器即可
    app.run(host="0.0.0.0", port=8000, threaded=True)
