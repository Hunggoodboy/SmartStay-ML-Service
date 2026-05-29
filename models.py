class roomPost:
    def __init__(self, acreage, district, city, interior, utilities):
        self.acreage = acreage
        self.district = district
        self.city = city
        self.interior = interior
        self.utilities = utilities

class predictResult:
    def __init__(self, predicted_price,rent_probability):
        self.predicted_price = predicted_price
        self.rent_probability = rent_probability