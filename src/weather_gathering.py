#%%

import re
import json
from help_functions import PESISTULOKSET_HEADERS, FMI_XML_HEADERS, get_with_retry

#%%

def get_weather_information(city,date):
    '''Collect the city's hourly weather data for that day  
       The query returns the hourly air temperature average,
       maximum and minimum, relative humidity average, wind speed average 
       and 10-minute average maximum and minimum, wind direction average,
       wind gust speed (3-second average) maximum, precipitation, 
       rain intensity maximum, atmospheric pressure average and
       the most significant weather code (12 codes * 2h = length 24 array)
    Args:
        City (string): Name of the city 
        Date (sring): yy-mmm-ddThh:mm:ss:msZ

    Returns:
        float: Remaining Money

    Exmple:
        get_weather_information("Kempele","2022-08-16T14:30:00.000000Z")
    '''
    if not city or not date:
        print("Error, not city or date")
        return None

    date_extract_pattern = "\d{4}[/-]\d{2}[/-]\d{2}T\d{2}[:]\d{2}[:]\d{2}"
    iso_date_start = re.findall(date_extract_pattern, date)
    if not iso_date_start:
        print("Erro parsing the date")
        return []
    iso_date_start = iso_date_start[0] + "Z"
    iso_date_end = iso_date_start[0:11] + str(int(iso_date_start[11:13])+2) + iso_date_start[13:20]

    stored_query_id = 'fmi::observations::weather::hourly::multipointcoverage'
    req = ('http://opendata.fmi.fi/wfs/fin?service=WFS&version=2.0.0'
        f'&request=GetFeature&storedquery_id={stored_query_id}&place={city}&'
        f'starttime={iso_date_start}&endtime={iso_date_end}')
    response = get_with_retry(req, headers=FMI_XML_HEADERS)
    response.encoding = 'utf-8-sig' 
    # TODO need library importing
    #data_dict = xmltodict.parse(response.text)
    data_dict = {}
    weather_obs = []
    try:
        weather_obs = data_dict['wfs:FeatureCollection']['wfs:member']['omso:GridSeriesObservation']['om:result']['gmlcov:MultiPointCoverage']['gml:rangeSet']['gml:DataBlock']['gml:doubleOrNilReasonTupleList']
        weather_obs = [i for i in weather_obs.split(' ') if i and i !='\n']
        weather_obs = weather_obs[0:26]
    except KeyError:
        print("Key error in weather gathering")
        print(req)
        print(f'{city}')
    return weather_obs

def get_weather_information_simple(id, *, match_details=None):
    """Return reported rain and wind flags, or an empty list when unavailable."""
    if match_details is None:
        apiKey = "wRX0tTke3DZ8RLKAMntjZ81LwgNQuSN9"
        req = f'https://api.pesistulokset.fi/api/v1/public/match?id={id}&apikey={apiKey}'
        response = get_with_retry(req, headers=PESISTULOKSET_HEADERS)
        if response.status_code != 200:
            return []
        response.encoding = 'utf-8-sig' 
        match_details = json.loads(response.text)

    if not isinstance(match_details, dict):
        return []
    weather = match_details.get("details")
    if not isinstance(weather, dict):
        return []
    flags = (("windy", weather.get("windy")), ("rainy", weather.get("rainy")))
    if any(value is None for _, value in flags):
        return []
    return [label for label, value in flags if value] or ["calm"]


# %%
