"""
ASGI config for sentiment_project project.

It exposes the ASGI callable as a module-level variable named ``application``.

For more information on this file, see
https://docs.djangoproject.com/en/5.2/howto/deployment/asgi/
"""

import os
import logging

try:
	from django.core.asgi import get_asgi_application
except Exception as exc:
	# Provide a clearer error message if Django is not available or import fails.
	logging.error("Failed to import Django ASGI application: %s", exc)
	raise RuntimeError(
		"Django is not installed or failed to import. Install Django and ensure "
		"your PYTHONPATH and virtualenv are configured correctly."
	) from exc


os.environ.setdefault("DJANGO_SETTINGS_MODULE", "sentiment_project.settings")

application = get_asgi_application()
