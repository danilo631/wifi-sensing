import json

import pytest

from wifisense.csi import iter_csi_samples
from wifisense.serial_csi import SerialCsiLogger

HEADER = "type,seq,mac,rssi,rate,noise_floor,fft_gain,agc_gain,channel,local_timestamp,sig_len,rx_format,len,first_word,data"
MAC = "00:11:22:33:44:55"


def compact(t):
    return f'CSI_DATA,2,{MAC},-45,1,-96,2,3,6,{t},10,0,8,1,"[0,0,1,2,3,4,6,8]"'


def test_classic_and_compact_packets():
    classic = f'CSI_DATA,2,{MAC},-45,1,0,0,0,0,0,0,0,0,0,-96,0,6,0,855,0,10,0,8,1,"[0,0,1,2,3,4,6,8]"'
    for text in (compact(855), classic):
        packet = SerialCsiLogger._parse_line(text)
        assert packet["esp_timestamp_us"] == 855
        assert packet["channel"] == 6 and packet["noise_floor"] == -96
        assert json.loads(packet["amplitude_json"]) == [5, 10]
        assert MAC not in json.dumps(packet)


def test_timings_and_wrapping(tmp_path):
    path = tmp_path / "esp.csv"
    path.write_text("\n".join([HEADER, compact(-10), compact(5), compact(1)]))
    a, b, c = iter_csi_samples(path)
    assert b.timestamp_ns - a.timestamp_ns == 15_000
    assert c.timestamp_ns - b.timestamp_ns > 10**9
    assert a.features == {
        "rssi": -45,
        "noise_floor": -96,
        "channel": 6,
        "amplitude_0": 5,
        "amplitude_1": 10,
    }
    logger = SerialCsiLogger("COM1", tmp_path / "new.csv")
    assert logger._map_esp_timestamp(2**32 - 10, 10**9, radio=True) == 10**9
    assert logger._map_esp_timestamp(5, 10**9 + 20_000, radio=True) == 10**9 + 15_000


@pytest.mark.parametrize(
    "invalid",
    [
        compact(1).replace(",8,1,", ",4,1,"),
        compact(1).replace("[0,0", "[200,0"),
        compact(1).replace("[0,0", "[true,0"),
        compact(1)[:-1],
    ],
)
def test_truncated_or_incompatible_packets(invalid):
    with pytest.raises(ValueError) as error:
        SerialCsiLogger._parse_line(invalid)
    assert MAC not in str(error.value)
