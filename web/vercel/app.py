"""Vercel's FastAPI entrypoint."""

from web.demo import create_demo

app = create_demo()
