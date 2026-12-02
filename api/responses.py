"""Module for defining custom API response parsers and content types.
This module is used by the API server to convert the output of the requested
method into the desired format.
"""

import logging

from . import config

logger = logging.getLogger(__name__)
logger.setLevel(config.LOG_LEVEL)


def json_response(result, **options):  # pylint: disable=unused-argument
    """Converts the prediction results into json return format.

    `hfloader.predict` already returns plain JSON data (masks are base64
    encoded PNG images), so the result is returned as it is.

    Arguments:
        result -- Result value from call, a dict.
        options -- Not used.

    Returns:
        The result as a json dictionary.
    """
    logger.debug("Response result: %s", result)
    return result


content_types = {
    "application/json": json_response,
}
