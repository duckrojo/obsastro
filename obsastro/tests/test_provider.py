import pytest

from obsastro.api_provider.api_exceptions import ApiServiceError, SimbadProviderError
from obsastro.api_provider.provider import with_fallback


class RecordingFallback:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.args = None
        self.kwargs = None

    def request(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        if self.error is not None:
            raise self.error
        return self.result


class ProviderWithFallback:
    def __init__(self, fallback=None):
        self._fallback = fallback

    @with_fallback
    def request(self, object_name, *, verbose=False):
        """Request data for an object."""
        return object_name, verbose


class FailingProvider:
    def __init__(self, error, fallback=None):
        self.error = error
        self._fallback = fallback

    @with_fallback
    def request(self, object_name, *, verbose=False):
        raise self.error


def test_with_fallback_returns_successful_result_unchanged():
    provider = ProviderWithFallback()

    result = provider.request("M31", verbose=True)

    assert result == ("M31", True)


@pytest.mark.parametrize(
    "error",
    [ApiServiceError("service error"), SimbadProviderError("simbad error")],
)
def test_with_fallback_forwards_arguments_and_returns_fallback_result(error):
    fallback_result = object()
    fallback = RecordingFallback(result=fallback_result)
    provider = FailingProvider(error, fallback)

    result = provider.request("M31", verbose=True)

    assert result is fallback_result
    assert fallback.args == ("M31",)
    assert fallback.kwargs == {"verbose": True}


def test_with_fallback_reraises_original_error_when_fallback_is_missing():
    provider = FailingProvider(ApiServiceError("service error"))
    error = provider.error

    with pytest.raises(ApiServiceError) as exc_info:
        provider.request("M31")

    assert exc_info.value is error


def test_with_fallback_reraises_original_error_when_fallback_attribute_is_missing():
    provider = FailingProvider(ApiServiceError("service error"))
    del provider._fallback

    with pytest.raises(ApiServiceError) as exc_info:
        provider.request("M31")

    assert exc_info.value is provider.error


def test_with_fallback_does_not_handle_unrelated_errors():
    error = ValueError("unexpected error")
    provider = FailingProvider(error, RecordingFallback())

    with pytest.raises(ValueError) as exc_info:
        provider.request("M31")

    assert exc_info.value is error
    assert provider._fallback.args is None


def test_with_fallback_does_not_wrap_fallback_errors():
    fallback_error = RuntimeError("fallback failed")
    provider = FailingProvider(ApiServiceError("service error"), RecordingFallback(error=fallback_error))

    with pytest.raises(RuntimeError) as exc_info:
        provider.request("M31")

    assert exc_info.value is fallback_error


def test_with_fallback_preserves_wrapped_function_metadata():
    assert ProviderWithFallback.request.__name__ == "request"
    assert ProviderWithFallback.request.__doc__ == "Request data for an object."