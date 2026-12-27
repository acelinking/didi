import unittest

from didi_taxi.didi_service import extract_order_id, extract_status, parse_estimate, parse_places

ESTIMATE_TEXT = """可用车型及对应product_category：
1. 特惠快车 (product_category: 201)
2. 快车 (product_category: 1)
3. 专车 (product_category: 8)
4. 豪华车 (product_category: 17)
【用户显示内容】
网约车价格预估结果：
1. 特惠快车: 约 10 元, 券后约7元 (品类代码: 201)
2. 快车: 约 15 元, 券后约10元 (品类代码: 1)
3. 专车: 约 30 元, 券后约25元 (品类代码: 8)
4. 豪华车: 约 100 元, 券后约85元 (品类代码: 17)

预估流程ID: 0ab76e4c6b144fd5771b050fb01055b0"""

PLACES_TEXT = (
    '[{"address":"北京市海淀区","address_all":"北京市海淀区中关村大街",'
    '"city":"北京市","display_name":"中关村","location":{"lng":116.316,"lat":39.983}},'
    '{"address":"北京市海淀区","address_all":"中关村地铁站",'
    '"city":"北京市","display_name":"中关村地铁站","location":{"lng":116.32,"lat":39.98}},'
    '{"address":"北京市海淀区","address_all":"上地",'
    '"city":"北京市","display_name":"上地","location":{"lng":116.30,"lat":40.05}}]'
)


class EstimateParserTest(unittest.TestCase):
    def test_parse_products_and_trace(self):
        estimate = parse_estimate(ESTIMATE_TEXT)
        self.assertEqual(estimate.trace_id, "0ab76e4c6b144fd5771b050fb01055b0")
        self.assertEqual(len(estimate.products), 4)
        first = estimate.products[0]
        self.assertEqual(first.name, "特惠快车")
        self.assertEqual(first.category, "201")
        self.assertEqual(first.price, 10)
        self.assertEqual(first.coupon_price, 7)


class PlaceParserTest(unittest.TestCase):
    def test_exact_match_ranks_first(self):
        places = parse_places(PLACES_TEXT, keyword="中关村", city="北京")
        self.assertEqual(places[0].name, "中关村")
        self.assertEqual(places[0].lng, "116.316")

    def test_city_penalty(self):
        places = parse_places(PLACES_TEXT, keyword="中关村", city="上海")
        self.assertEqual(len(places), 3)
        self.assertEqual(places[0].name, "中关村")

    def test_invalid_json_returns_empty(self):
        self.assertEqual(parse_places("体验版暂不支持此工具调用", keyword="中关村"), [])


class OrderParserTest(unittest.TestCase):
    def test_order_id_from_json(self):
        self.assertEqual(extract_order_id('{"order_id":"abc123456"}'), "abc123456")

    def test_order_id_from_text(self):
        self.assertEqual(extract_order_id("订单号：9876543210"), "9876543210")

    def test_status(self):
        self.assertEqual(extract_status("订单状态：司机已接单"), "司机已接单")


if __name__ == "__main__":
    unittest.main()