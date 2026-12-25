from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("surveillance", "0002_possible_fall_candidate"),
    ]

    operations = [
        migrations.AlterField(
            model_name="incident",
            name="incident_type",
            field=models.CharField(
                choices=[
                    ("RESTRICTED_AREA_ENTRY", "Restricted Area Entry"),
                    ("SUDDEN_MOVEMENT_ANOMALY", "Sudden Movement Anomaly"),
                    ("LOITERING", "Loitering"),
                    ("CROWD_ANOMALY", "Crowd Anomaly"),
                    ("VEHICLE_ANOMALY", "Vehicle Anomaly"),
                    ("POSSIBLE_VIOLENCE", "Possible Violence"),
                    ("GENERAL_ANOMALY", "General Anomaly"),
                    ("MULTIPLE_SIGNALS", "Multiple Signals"),
                    ("POSSIBLE_FALL_CANDIDATE", "Legacy: Possible Fall Candidate"),
                    ("FALL_DETECTION", "Legacy: Fall Detection"),
                    ("VIOLENCE", "Legacy: Violence"),
                    ("ABUSE", "Abuse"),
                    ("ARREST", "Arrest"),
                    ("ARSON", "Arson"),
                    ("ASSAULT", "Assault"),
                    ("BURGLARY", "Burglary"),
                    ("EXPLOSION", "Explosion"),
                    ("FIGHTING", "Fighting"),
                    ("ROAD_ACCIDENT", "Road Accident"),
                    ("ROBBERY", "Robbery"),
                    ("SHOOTING", "Shooting"),
                    ("SHOPLIFTING", "Shoplifting"),
                    ("STEALING", "Stealing"),
                    ("VANDALISM", "Vandalism"),
                ],
                max_length=50,
            ),
        ),
    ]
