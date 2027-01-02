"""Map the Overture ``taxonomy`` schema onto the repository's category list.

Overture releases from late 2026 replaced ``categories.primary`` with a
``taxonomy`` struct and ``basic_category``. For each place the most specific
label that exists in the category list is used.
"""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
import pandas as pd

_ALIASES = dict(
    pair.split("=")
    for pair in """
attorney_or_law_firm=lawyer professional_service=professional_services corporate_or_business_office=corporate_office
social_or_community_service=social_service_organizations psychology=psychologist architect=architectural_designer
historic_site=landmark_and_historical_building spa=spas video_film_production=broadcasting_media_production
dental_clinic=dentist doctors_office=doctor photography_service=photographer osteopathic_medicine=osteopathic_physician
b2b_service=business_to_business_services travel_service=travel_services psychotherapy=psychotherapist
psychiatry=psychiatrist legal_service=lawyer travel_agent=travel_agents naturopathic_medicine=naturopathic_holistic
dessert_shop=desserts bubble_tea_shop=bubble_tea government_office=government_services event_photography_service=event_photography
employment_agency=employment_agencies health_care=health_and_medical dance_studio=dance_school engineering_service=engineering_services
lodging=accommodation travel_and_transportation=transportation psychoanalysis=psychologist design_service=graphic_designer
sports_and_recreation=sports_and_recreation_venue exporter=importer_and_exporter nursing=nurse_practitioner
printing_service=printing_services tour_operator=tours hypnotherapy=alternative_medicine
complementary_and_alternative_medicine=alternative_medicine event_or_party_service=party_and_event_planning
bike_rental=bike_rentals building_or_construction_service=construction_services luggage_storage=luggage_store
translation_service=translation_services christian_place_of_worship=church_cathedral podiatry=podiatrist
outpatient_care_facility=medical_center service_apartment=accommodation counseling=counseling_and_mental_health
shipping_or_delivery_service=shipping_center b2b_advertising_and_marketing_service=advertising_agency
speech_therapy=speech_therapist b2b_marketing_consultant=marketing_consultant wellness_service=health_and_wellness_club
roman_catholic_place_of_worship=catholic_church chiropractic=chiropractor youth_organization=youth_organizations
janitorial_service=janitorial_services public_fountain=fountain food_and_drink=food theatrical_production=theatrical_productions
telecommunications_service=telecommunications security_service=security_systems cleaning_service=cleaning_services
dermatology=dermatologist skin_care_and_makeup=skin_care obstetrics_and_gynecology=obstetrician_and_gynecologist
media_service=media_agency ophthalmology=ophthalmologist police_station=police_department radiology=radiologist
courier_and_delivery_service=courier_and_delivery_services gelato_shop=gelato
""".split()
)


def _sequence(value: object) -> list:
    return list(value) if isinstance(value, (list, tuple, np.ndarray)) else []


def _label(value: object) -> str | None:
    return value if isinstance(value, str) else None


def resolve_categories(raw: pd.DataFrame, known: Collection[str]) -> pd.Series:
    """Return one category per row from ``primary/hierarchy/basic/alternates``.

    Rows with no known label keep their primary label.
    """
    out: list[str | None] = []
    for primary, hierarchy, basic, alternates in zip(
        raw["primary"], raw["hierarchy"], raw["basic"], raw["alternates"]
    ):
        primary = _label(primary)
        chain = [_ALIASES.get(h, h) for h in reversed(_sequence(hierarchy))]
        candidates = [primary, _ALIASES.get(primary), *chain, _label(basic), *_sequence(alternates)]
        out.append(next((c for c in candidates if c in known), primary))
    return pd.Series(out, index=raw.index, dtype=object)
