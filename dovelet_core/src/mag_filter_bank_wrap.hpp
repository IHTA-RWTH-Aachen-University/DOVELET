#ifndef MAG_FILTER_BANK_WRAP_HPP
#define MAG_FILTER_BANK_WRAP_HPP

#include <ITAThirdOctaveFilterbank.h>
#include <ITAThirdOctaveMagnitudeSpectrum.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <thread>
#include <chrono>

namespace nb = nanobind;

enum class ThirdOctFilterBankRealization
{
	FIR_SPLINE_LINEAR_PHASE,
	IIR_BIQUADS_ORDER10,
	IIR_BURG_ORDER4,
	IIR_BURG_ORDER10
};

/// \TODO the IIR filterbank only supports 44100 Hz sample rate
struct MagnitudeFilterBank
{
	std::unique_ptr<CITAThirdOctaveFilterbank> m_filter_bank;
	int m_block_size;

	MagnitudeFilterBank( ) = delete;

	MagnitudeFilterBank( double sample_rate, int block_size, ThirdOctFilterBankRealization method ) : m_block_size( block_size )
	{
		int raw_method = 0;
		switch( method )
		{
			case ThirdOctFilterBankRealization::FIR_SPLINE_LINEAR_PHASE:
				raw_method = CITAThirdOctaveFilterbank::FIR_SPLINE_LINEAR_PHASE;
				break;
			case ThirdOctFilterBankRealization::IIR_BIQUADS_ORDER10:
				raw_method = CITAThirdOctaveFilterbank::IIR_BIQUADS_ORDER10;
				break;
			case ThirdOctFilterBankRealization::IIR_BURG_ORDER4:
				raw_method = CITAThirdOctaveFilterbank::IIR_BURG_ORDER4;
				break;
			case ThirdOctFilterBankRealization::IIR_BURG_ORDER10:
				raw_method = CITAThirdOctaveFilterbank::IIR_BURG_ORDER10;
				break;
			default:
				break;
		}

		m_filter_bank = CITAThirdOctaveFilterbank::CreateUnique( sample_rate, block_size, raw_method );
	}

	nb::ndarray<float, nb::ndim<1>, nb::device::cpu, nb::numpy> process( nb::ndarray<float, nb::ndim<1>, nb::device::cpu, nb::numpy> input )
	{
		auto output = new float[m_block_size];
		m_filter_bank->Process( input.data( ), output );

		std::this_thread::sleep_for( std::chrono::milliseconds( 10 ) );

		nb::capsule owner( output, []( void *p ) noexcept { delete[](float *)p; } );

		return nb::ndarray<float, nb::ndim<1>, nb::device::cpu, nb::numpy>( output, { static_cast<size_t>( m_block_size ) }, owner );
	}

	void set_magnitudes( nb::ndarray<float, nb::shape<1, 31>, nb::device::cpu, nb::numpy> magnitudes, bool smooth_changeover = true )
	{
		ITABase::CThirdOctaveGainMagnitudeSpectrum gains;

		std::vector<float> magnitudes_vec( magnitudes.data( ), magnitudes.data( ) + magnitudes.size( ) );
		gains.SetMagnitudes( magnitudes_vec );

		m_filter_bank->SetMagnitudes( gains, smooth_changeover );

		std::this_thread::sleep_for( std::chrono::milliseconds( 10 ) );
	}
};

#endif // MAG_FILTER_BANK_WRAP_HPP