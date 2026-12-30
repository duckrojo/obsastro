import logging
from abc import abstractmethod, ABC
from functools import wraps
from typing import Generic, TypeVar, Callable

from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive
from astroquery.simbad import Simbad
from pyproj.datadir import set_data_dir

from obsastro.api_provider.api_exceptions import ApiServiceError, SimbadProviderError


T = TypeVar("T")  # this means that the result can be any type
logger = logging.getLogger(__name__)


def with_fallback(func: Callable) -> Callable:
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        try:
            return func(self, *args, **kwargs)
        except ApiServiceError:
            fallback = getattr(self, "_fallback", None)
            if fallback is None:
                raise
            return fallback.request(*args, **kwargs)

    return wrapper


class ApiResult(Generic[T]):
    """
    Generic container class, it will hold data of type T and T will be determined when the class is instantiated.
    Contains the result of a query to an API, including:
    - data: The actual data returned by the API.
    - success: Whether the request was successful or not.
    - error: Error message if the request failed.
    - source: Which provider returned this data.
    - is_fallback: Whether this data came from a fallback source (e.g., if the primary source failed).
    This class is used to provide a consistent interface for handling API responses, allowing for type hinting and better error handling.

    Example usage:
    ```python
        apiService = ApiService(verbose=True, simbad_votable_fields=["ra", "dec", "otype"])
        result = apiService.request_simbad(object_name="M31", wildcard=True)
        if result.success:
            # Use the data with full type hinting support
            star_data = result.data
        else:
            print(f"Error: {result.error}")
    ```

    """

    def __init__(self,
                 data: T = None,
                 success: bool = False,
                 error: str = None,
                 source: str = None,
                 is_fallback: bool = False
                 ):
        self.data = data  # the actual data returned
        self.success = success  # whether the request was successful or not
        self.error = error  # error message if the request failed
        self.source = source  # which provider returned this data
        self.is_fallback = is_fallback  # whether this came from a fallback source


class DataProviderInterface(ABC):
    """
    Abstract class that defines the interface that all data providers must implement.
    """

    _fallback: "DataProvider|None"

    @abstractmethod
    def request(self, **kwargs) -> ApiResult:
        """
        Method that will be used to request data from the provider.
        It will return an ApiResult object.
        """
        pass

    @abstractmethod
    def supported_params(self) -> list:
        """
        Method that will return a list of parameters that the provider supports.
        """
        pass
    # NOTE: These two method are not specified, because they need to be implemented in the concrete classes.


class DataProvider(DataProviderInterface):
    def __init__(self,
                 fallbacks: "type[DataProvider]|list[type[DataProvider]]|None"=None,
                 **kwargs):
        self._provider = None
        self._fallback = None
        self.set_fallbacks(fallbacks)

    def set_fallbacks(self, fallbacks: "type[DataProvider]|list[type[DataProvider]]|None"):
        if fallbacks is None or not fallbacks:
            return

        if not isinstance(fallbacks, list):
            fallbacks = [fallbacks]
        self._fallback = fallbacks[0](fallbacks=fallbacks[1:])

    def request(self, **kwargs) -> ApiResult:
        raise NotImplementedError

    def supported_params(self) -> list:
        raise NotImplementedError


class AstroqueryProvider(DataProvider):
    pass


class SimbadProvider(AstroqueryProvider):
    def __init__(self, simbad_votable_fields=None,
                 fallbacks=None):

        super().__init__(simbad_votable_fields=simbad_votable_fields,
                         fallbacks=fallbacks)
        self._provider = Simbad()
        if fallbacks is None:  # by default add mirror fallback
            self.set_fallbacks(SimbadMirrorProvider)

        if simbad_votable_fields is not None:
            try:
                self._provider.add_votable_fields(*simbad_votable_fields)
            except Exception as e:
                logger.error(f"Error adding votable fields: {e}")
                raise SimbadProviderError(
                    message=f"Error adding votable fields: {e}",
                    provider=self.__class__.__name__
                )

    def supported_params(self) -> list:
        return ["object_name", "verbose", "wildcard", "criteria", "get_query_payload"]

    @with_fallback
    def request(self, **kwargs) -> ApiResult:
        """
        Method that handles queries to SIMBAD.
        Args:
            **kwargs: Additional parameters to pass to the query.

        Returns:
            ApiResult: Result of the query. It will contain the data, success, error, source and is_fallback attributes.
        """

        # we pop verbose argument since it's not used by the request class.
        verbose = kwargs.pop("verbose", False)
        # Extract the parameters that are supported by the provider
        kwargs = {key: value for key, value in kwargs.items() if key in self.supported_params()}

        if verbose:
            logger.info(f"Querying SIMBAD {self._provider.server} with params:\n {kwargs}")
            print(f"Querying SIMBAD {self._provider.server} with params:\n {kwargs}")

        try:
            response = self._provider.query_object(**kwargs)
            print(f"alkda;ldsk{response}")
            return ApiResult(
                data=response,
                success=True,
                source=self.__class__.__name__,
            )
        except Exception as e:
            logger.error(f"Error querying DataBase: {e}")
            raise SimbadProviderError(message=f"Error querying DataBase: {e}",)


class SimbadMirrorProvider(SimbadProvider):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._provider.server = 'simbad.harvard.edu'


class ExoplanetProvider(AstroqueryProvider):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._provider = NasaExoplanetArchive()

    def supported_params(self) -> list:
        return ["object_name", "verbose", "table", "get_query_payload", "regularize", "select", "where", "order"]

if __name__ == "__main__":
    provider = SimbadProvider()
    result = provider.request(object_name="M31", verbose=True)
    print(result)