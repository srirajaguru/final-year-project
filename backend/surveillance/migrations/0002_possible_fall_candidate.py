from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("surveillance", "0001_initial"),
    ]

    operations = [
        migrations.AlterField(
            model_name="incident",
            name="incident_type",
            field=models.CharField(
                choices=[
                    ("RESTRICTED_AREA_ENTRY", "Restricted Area Entry"),
                    ("POSSIBLE_FALL_CANDIDATE", "Possible Fall Candidate"),
                    ("FALL_DETECTION", "Fall Detection"),
                    ("VIOLENCE", "Violence"),
                    ("MULTIPLE_SIGNALS", "Multiple Signals"),
                ],
                max_length=50,
            ),
        ),
    ]
