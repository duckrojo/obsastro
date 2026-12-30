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
handler = logging.StreamHandler()
handler.setLevel(logging.DEBUG)
logger.addHandler(handler)

def with_fallback(func: Callable) -> Callable:
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        try:
            return func(self, *args, **kwargs)
        except ApiServiceError:
            fallback = getattr(self, "_fallback", None)
            if fallback is None:
                raise
            logger.info(f"Attempt failed, falling back to '{fallback}'")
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

    @abstractmethod
    def set_fallbacks(self, fallbacks: "type[DataProvider]|list[type[DataProvider]]|None"):
        """
        Method that will set the fallback method overwriting any defaults.  It will clear all fallbacks if run with
        None, or no keywords
        """
        pass
    # NOTE: These two method are not specified, because they need to be implemented in the concrete classes.

    @abstractmethod
    def add_fallbacks(self, fallbacks: "type[DataProvider]|list[type[DataProvider]]|None"):
        """
        Method that will adds fallbacks, keeping the defaults first.
        """
        pass
    # NOTE: These two method are not specified, because they need to be implemented in the concrete classes.


class DataProvider(DataProviderInterface):
    _fallback = None

    def __init__(self,
                 fallbacks: "type[DataProvider]|list[type[DataProvider]]|None"=None,
                 add_fallbacks: "type[DataProvider]|list[type[DataProvider]]|None"=None,
                 **kwargs):
        self._provider = None

        if fallbacks is not None:  # otherwise it will clear all fallbacks
            self.set_fallbacks(fallbacks)
        self.add_fallbacks(add_fallbacks)

    def add_fallbacks(self, fallbacks: "type[DataProvider]|list[type[DataProvider]]|None"):
        if fallbacks is None or not fallbacks:
            return

        if not isinstance(fallbacks, list):
            fallbacks = [fallbacks]
        if self._fallback is not None:
            self._fallback.add_fallbacks(fallbacks)
        else:
            self._fallback = fallbacks[0](fallbacks=fallbacks[1:])


    def set_fallbacks(self, fallbacks: "type[DataProvider]|list[type[DataProvider]]|None"):
        self._fallback = None
        self.add_fallbacks(fallbacks)

    def request(self, **kwargs) -> ApiResult:
        raise NotImplementedError

    def supported_params(self) -> list:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"Generic Data Provider {self.__class__.__name__}, should be subclassed"


class AstroqueryProvider(DataProvider):
    pass


class SimbadProvider(AstroqueryProvider):
    def __init__(self, simbad_votable_fields=None,
                 **kwargs):

        super().__init__(simbad_votable_fields=simbad_votable_fields,
                         **kwargs)
        if type(self) is SimbadProvider:
            self.add_fallbacks(SimbadHarvardMirrorProvider)

        self._provider = Simbad()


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
        return ["object_name", "wildcard", "criteria", "get_query_payload"]

    @with_fallback
    def request(self, **kwargs) -> ApiResult:
        """
        Method that handles queries to SIMBAD.
        Args:
            **kwargs: Additional parameters to pass to the query.

        Returns:
            ApiResult: Result of the query. It will contain the data, success, error, source and is_fallback attributes.
        """

        # Extract the parameters that are supported by the provider
        kwargs = {key: value for key, value in kwargs.items() if key in self.supported_params()}

        logger.info(f"Querying {self}")
        logger.debug(f"Querying SIMBAD {self._provider.server} with params:\n   {kwargs}")

        try:
            response = self._provider.query_object(**kwargs)
            print(f"aaaaa {response}", flush=True)
            return ApiResult(
                data=response,
                success=True,
                source=self.__class__.__name__,
            )
        except Exception as e:
            logger.debug(f"Error querying DataBase: {e}")
            raise SimbadProviderError(message=f"Error querying DataBase: {e}",)

    def __repr__(self) -> str:
        return f"Simbad Data Provider, original CDS source"


class SimbadHarvardMirrorProvider(SimbadProvider):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._provider.server = 'simbad.harvard.edu'

    def __repr__(self) -> str:
        return f"Simbad Data Provider, Harvard Mirror"



class ExoplanetProvider(AstroqueryProvider):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._provider = NasaExoplanetArchive()

    def supported_params(self) -> list:
        return ["object_name", "verbose", "table", "get_query_payload", "regularize", "select", "where", "order"]

if __name__ == "__main__":
    provider = SimbadProvider()
    print("debug", flush=True)
    logger.setLevel(logging.DEBUG)
    result = provider.request(object_name="m1", verbose=True)
    print(result)

    print("now default", flush=True)
    logger.setLevel(logging.INFO)
    result = provider.request(object_name="m1")
    print(result)

    print("now quiet",flush=True)
    logger.setLevel(logging.WARN)
    result = provider.request(object_name="m1", quiet=True)
    print(result)
