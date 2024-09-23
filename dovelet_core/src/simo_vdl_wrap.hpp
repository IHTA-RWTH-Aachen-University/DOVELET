#ifndef SIMO_VDL_WRAP_HPP
#define SIMO_VDL_WRAP_HPP


#include <ITASIMOVariableDelayLine.h>
#include <ITASampleBuffer.h>
#include <ITASampleFrame.h>
#include <cstring>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

namespace nb = nanobind;


using sample_buffer_t = typename nb::ndarray<float, nb::ndim<1>, nb::device::cpu, nb::numpy>;

struct SIMOVariableDelayLine
{
	int m_block_size;
	CITASIMOVariableDelayLine vdl;

	SIMOVariableDelayLine( ) = delete;

	SIMOVariableDelayLine( double sample_rate, int block_size, int max_delay_samples, EVDLAlgorithm vdl_algorithm )
	    : m_block_size( block_size )
	    , vdl( sample_rate, block_size, max_delay_samples, vdl_algorithm )
	{
	}

	int add_cursor( ) { return vdl.AddCursor( ); }

	void set_delay_time( int cursor_id, float delay ) { vdl.SetDelayTime( cursor_id, delay ); }

	void set_delay( int cursor_id, int delay ) { vdl.SetDelaySamples( cursor_id, delay ); }

	void increment( ) { vdl.Increment( ); }

	nb::ndarray<float, nb::ndim<1>, nb::device::cpu, nb::numpy> read_block( int cursor_id )
	{
		ITASampleBuffer sample_buffer( m_block_size );
		vdl.ReadBlock( cursor_id, &sample_buffer );

		auto data = new float[m_block_size];
		std::memcpy( data, sample_buffer.GetData( ), m_block_size * sizeof( float ) );
		nb::capsule owner( data, []( void *p ) noexcept { delete[](float *)p; } );

		return nb::ndarray<float, nb::ndim<1>, nb::device::cpu, nb::numpy>( data, { static_cast<size_t>( m_block_size ) }, owner );
	}

	nb::ndarray<float, nb::ndim<2>, nb::device::cpu, nb::numpy> read_block_and_increment( )
	{
		ITASampleFrame sample_frame( vdl.GetNumCursors( ), m_block_size );
		vdl.ReadBlockAndIncrement( &sample_frame );

		auto data = new float[m_block_size * vdl.GetNumCursors( )];

		for( int i = 0; i < vdl.GetNumCursors( ); i++ )
		{
			std::memcpy( data + i * m_block_size, sample_frame[i].GetData( ), m_block_size * sizeof( float ) );
		}
		nb::capsule owner( data, []( void *p ) noexcept { delete[](float *)p; } );

		return nb::ndarray<float, nb::ndim<2>, nb::device::cpu, nb::numpy>( data, { static_cast<size_t>( vdl.GetNumCursors( ) ), static_cast<size_t>( m_block_size ) },
		                                                                    owner );
	}

	void write_block( sample_buffer_t data )
	{
		ITASampleBuffer buffer( m_block_size );

		buffer.write( data.data( ), m_block_size, 0 );
		std::memcpy( buffer.GetData( ), data.data( ), m_block_size * sizeof( float ) );

		vdl.WriteBlock( &buffer );
	}
};

#endif // SIMO_VDL_WRAP_HPP